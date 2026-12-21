"""v5 analysis: corpus loading + Gate G0 (Task 2); frozen HMM + Gates
G-A/G-C on the primary corpus (Task 3). Task 4 extends this further.

Run from the repo root:  python scripts/v5_analysis.py
Loads data/raw/synthetic/*.npz produced by scripts/generate_v5_corpus.py
and prints the G0 synchrony-contrast verdict recorded in docs/analysis-v5.md.

Task 3 applies the v4 frozen pipeline unchanged (HMM_CONFIG, unsmoothed
5 invariant features, pooled standardisation, Viterbi, lag-1 kernels) to
the synthetic corpus, reusing the reviewed helpers in scripts/v4_analysis.py.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from trace_atlas.calcium import band_indices, transition_counts  # noqa: E402
from trace_atlas.collective import frame_features  # noqa: E402
from trace_atlas.hmm_states import HMM_CONFIG, decode_hmm  # noqa: E402
from trace_atlas.kernel import stationary_distribution  # noqa: E402
from trace_atlas.synthetic import (  # noqa: E402
    BLOCKED_SEEDS,
    CONTROL_SEEDS,
    Recording,
    condition_contrast,
    mean_pairwise_corr,
)

# Reuse the reviewed v4 gate/kernel helpers verbatim (protocol exactly as v4).
_spec = importlib.util.spec_from_file_location(
    "v4_analysis", Path(__file__).resolve().parent / "v4_analysis.py"
)
v4 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(v4)

CORPUS_DIR = (
    Path(__file__).resolve().parent.parent / "data" / "raw" / "synthetic"
)
DOC_PATH = Path(__file__).resolve().parent.parent / "docs" / "analysis-v5.md"
G0_THRESHOLD = 0.20

# Task 3 frozen gates (identical to v4).
N_STATES = HMM_CONFIG["n_components"]  # 4, frozen
TAU = 1
TAU_FALLBACK = 2
G_A_THRESHOLD = 0.80
G_C_THRESHOLD = 0.15
FEATURE_ORDER = v4.FEATURE_ORDER
TASK3_MARKER = "## Task 3 — Frozen HMM construction + Gates G-A/G-C"
TASK4_MARKER = "## Task 4 — Condition recovery (Gate G-B) + Arm V"
G_B_ACCURACY_THRESHOLD = 0.90
G_B_DISTANCE_RATIO = 2.0
BAND_LAG = 10
N_BANDS = 3

# Frozen roster (pre-registered denominator = 40): a missing/failed file is
# recorded as a recording-level error, never a silently smaller denominator.
EXPECTED_RECORDINGS = tuple(
    [("control", seed) for seed in CONTROL_SEEDS]
    + [("blocked", seed) for seed in BLOCKED_SEEDS]
)
EXPECTED_N_RECORDINGS = len(EXPECTED_RECORDINGS)  # 40


def load_corpus(corpus_dir: Path = CORPUS_DIR) -> list[Recording]:
    """Load the frozen roster of recordings (control first, then blocked).

    The set of ``*.npz`` files under ``corpus_dir`` must equal
    ``EXPECTED_RECORDINGS`` exactly: a stray or missing file raises
    ``ValueError`` rather than silently changing the denominator shared
    by G0, the primary analysis, and the exploratory comparator.
    """
    corpus_dir = Path(corpus_dir)
    files = {p.stem: p for p in corpus_dir.glob("*.npz")}
    expected_labels = {f"{cond}_{seed}" for cond, seed in EXPECTED_RECORDINGS}
    stray = sorted(set(files) - expected_labels)
    if stray:
        raise ValueError(
            f"stray recording file(s) not in frozen roster of "
            f"{EXPECTED_N_RECORDINGS}: {stray} under {corpus_dir}"
        )
    missing = [
        f"{cond}_{seed}"
        for cond, seed in EXPECTED_RECORDINGS
        if f"{cond}_{seed}" not in files
    ]
    if missing:
        raise ValueError(
            f"missing expected recording file(s) from frozen roster of "
            f"{EXPECTED_N_RECORDINGS}: {missing} under {corpus_dir}"
        )
    records: list[Recording] = []
    for condition, seed in EXPECTED_RECORDINGS:
        label = f"{condition}_{seed}"
        with np.load(files[label]) as data:
            record = Recording(
                traces=data["traces"],
                condition=str(data["condition"]),
                seed=int(data["seed"]),
            )
        if record.condition != condition or record.seed != seed:
            raise ValueError(
                f"{label}.npz contains condition/seed "
                f"{record.condition}_{record.seed}, expected {label}"
            )
        records.append(record)
    records.sort(key=lambda r: (r.condition != "control", r.seed))
    return records


def g0_result(records: list[Recording]) -> dict:
    """Gate G0: |mean pairwise corr difference between conditions| >= 0.20."""
    per_condition = {
        cond: float(
            np.mean([mean_pairwise_corr(r) for r in records if r.condition == cond])
        )
        for cond in ("control", "blocked")
    }
    contrast = condition_contrast(records)
    return {
        "per_condition_mean_pairwise_corr": per_condition,
        "contrast": contrast,
        "threshold": G0_THRESHOLD,
        "pass": bool(contrast >= G0_THRESHOLD),
    }


def zscore_traces(traces: np.ndarray) -> np.ndarray:
    """Per-cell z-scoring (population std; zero-variance rows -> zeros).

    The v4 input contract (``frame_features``) is per-cell z-scored traces;
    v4 files already satisfy it, synthetic files store raw voltage, so the
    same per-cell standardisation is applied here before featurisation.
    """
    traces = np.asarray(traces, dtype=float)
    mean = traces.mean(axis=1, keepdims=True)
    sd = traces.std(axis=1, keepdims=True)
    return np.divide(traces - mean, sd, out=np.zeros_like(traces), where=sd > 0)


def recording_features(record: Recording) -> dict:
    """Unsmoothed per-frame features for one recording (5 invariant features)."""
    traces = record.traces
    if traces.ndim != 2 or traces.shape[0] == 0 or traces.shape[1] == 0:
        raise ValueError(
            f"{record.condition}_{record.seed}: expected non-empty 2D, "
            f"got {traces.shape}"
        )
    feats = frame_features(zscore_traces(traces))
    X = np.column_stack([feats[name] for name in FEATURE_ORDER])
    return {
        "label": f"{record.condition}_{record.seed}",
        "condition": record.condition,
        "seed": int(record.seed),
        "n_cells": int(traces.shape[0]),
        "n_frames": int(traces.shape[1]),
        "X": X,
    }


def load_recording_features(
    corpus_dir: Path = CORPUS_DIR,
) -> tuple[list[dict], list[dict]]:
    """Unsmoothed features for every recording under ``corpus_dir``.

    Returns ``(recordings, errors)`` in frozen roster order. A missing or
    unloadable file appears in ``errors`` instead, with denominator 40.
    """
    recordings: list[dict] = []
    errors: list[dict] = []
    files = {p.stem: p for p in Path(corpus_dir).glob("*.npz")}
    for condition, seed in EXPECTED_RECORDINGS:
        label = f"{condition}_{seed}"
        path = files.get(label)
        if path is None:
            errors.append(
                {
                    "label": label,
                    "error": f"FileNotFoundError: {label}.npz missing under "
                    f"{corpus_dir}",
                }
            )
            continue
        try:
            with np.load(path) as data:
                record = Recording(
                    traces=data["traces"],
                    condition=str(data["condition"]),
                    seed=int(data["seed"]),
                )
            recordings.append(recording_features(record))
        except Exception as exc:  # failure stays visible, denominator 40
            errors.append({"label": label, "error": f"{type(exc).__name__}: {exc}"})
    return recordings, errors


def run_hmm_analysis(corpus_dir: Path = CORPUS_DIR) -> dict:
    """Task 3: full v4 frozen pipeline + Gates G-A/G-C on the synthetic corpus.

    Mirrors ``v4_analysis.run_analysis`` exactly, with recordings in place
    of bots. Plain dict result (importable for Task 4); no file I/O beyond
    loading the corpus.
    """
    recordings, errors = load_recording_features(corpus_dir)
    n_total = len(recordings) + len(errors)
    if n_total != EXPECTED_N_RECORDINGS:
        raise ValueError(
            f"denominator drift: {n_total} recording entr(ies) "
            f"(recordings + errors) vs frozen roster of {EXPECTED_N_RECORDINGS}"
        )
    if not recordings:
        raise ValueError("no recordings loaded; cannot fit pooled HMM")

    model, mean, sd = v4.fit_full_hmm(recordings)
    labels_by_recording = v4.decode_all_bots(recordings, model, mean, sd)
    pooled_labels = np.concatenate(labels_by_recording)
    occupancy = np.bincount(pooled_labels, minlength=N_STATES)

    P_pool, counts_pool = v4.pooled_kernel(labels_by_recording, N_STATES, lag=1)
    degenerate = v4.degenerate_states(counts_pool)
    if degenerate:
        stationary = np.full(N_STATES, np.nan)
    else:
        stationary = stationary_distribution(P_pool)

    ga = v4.gate_a(recordings, model, mean, sd)
    ga_pass = bool(ga["ari"] >= G_A_THRESHOLD)
    gc1 = v4.gate_c(labels_by_recording, tau=TAU)
    gc1_pass = bool(np.isfinite(gc1["ck"]) and gc1["ck"] < G_C_THRESHOLD)

    gc2 = None
    gc_pass_tau = None
    if gc1_pass:
        gc_pass_tau = TAU
    else:
        # Single pre-declared fallback, evaluated once.
        gc2 = v4.gate_c(labels_by_recording, tau=TAU_FALLBACK)
        if np.isfinite(gc2["ck"]) and gc2["ck"] < G_C_THRESHOLD:
            gc_pass_tau = TAU_FALLBACK

    return {
        "recordings": [
            {
                "label": r["label"],
                "condition": r["condition"],
                "seed": r["seed"],
                "n_cells": r["n_cells"],
                "n_frames": r["n_frames"],
                "X": r["X"],
                "labels": labels,
            }
            for r, labels in zip(recordings, labels_by_recording)
        ],
        "features": recordings,
        "errors": errors,
        "n_recordings_total": n_total,
        "n_recordings_used": len(recordings),
        "pooled_frames": int(pooled_labels.size),
        "model": model,
        "mean": mean,
        "sd": sd,
        "monitor": v4.monitor_info(model),
        "monitor_b": ga["monitor_b"],
        "labels_by_recording": labels_by_recording,
        "occupancy": occupancy,
        "degenerate_states": degenerate,
        "P_pool": P_pool,
        "counts_pool": counts_pool,
        "stationary": stationary,
        "gate_a": ga,
        "gate_a_pass": ga_pass,
        "gate_c_tau1": gc1,
        "gate_c_tau1_pass": gc1_pass,
        "gate_c_tau2": gc2,
        "gate_c_pass_tau": gc_pass_tau,
        "gate_c_pass": gc_pass_tau is not None,
    }


def _row_normalise(counts: np.ndarray) -> np.ndarray:
    """Row-normalise counts; an all-zero row stays all zero (absent state)."""
    counts = np.asarray(counts, dtype=float)
    totals = counts.sum(axis=1, keepdims=True)
    return np.divide(counts, totals, out=np.zeros_like(counts), where=totals > 0)


def fingerprint_from_labels(
    labels: np.ndarray, n_states: int = N_STATES, lag: int = 1
) -> dict:
    """Frozen fingerprint: occupancy (n_states,) + lag-1 kernel (n_states^2).

    Kernel rows for states never left within this sequence stay zero;
    no silent substitution. ``lag`` is frozen at 1 for the primary gate.
    """
    labels = np.asarray(labels)
    if labels.ndim != 1 or labels.size == 0:
        raise ValueError("labels must be a non-empty 1D sequence")
    if lag < 1 or lag >= labels.size:
        raise ValueError(f"lag={lag} must be in [1, n_frames={labels.size})")
    if labels.min() < 0 or labels.max() >= n_states:
        raise ValueError(f"labels out of range [0, {n_states})")
    occupancy = np.bincount(labels, minlength=n_states) / labels.size
    counts = np.zeros((n_states, n_states), dtype=int)
    np.add.at(counts, (labels[:-lag], labels[lag:]), 1)
    return {"occupancy": occupancy, "kernel": _row_normalise(counts), "counts": counts}


def fingerprint_distance(a: dict, b: dict) -> float:
    """Frozen distance d = L1(occupancy) + L1(kernel)."""
    return float(
        np.abs(np.asarray(a["occupancy"], float) - np.asarray(b["occupancy"], float)).sum()
        + np.abs(np.asarray(a["kernel"], float) - np.asarray(b["kernel"], float)).sum()
    )


def fingerprint_centroid(fps: list[dict]) -> dict:
    """Elementwise mean fingerprint over ``fps`` (training fold members)."""
    if not fps:
        raise ValueError("centroid of no fingerprints")
    return {
        "occupancy": np.mean([f["occupancy"] for f in fps], axis=0),
        "kernel": np.mean([f["kernel"] for f in fps], axis=0),
    }


def loro_centroids(fps: list[dict], conditions: list[str]) -> list[dict]:
    """Per-fold centroids using training recordings ONLY (held-out excluded)."""
    if len(fps) != len(conditions):
        raise ValueError("fps/conditions length mismatch")
    conds = sorted(set(conditions))
    folds = []
    for i in range(len(fps)):
        fold = {}
        for cond in conds:
            members = [fps[j] for j in range(len(fps)) if j != i and conditions[j] == cond]
            if not members:
                raise ValueError(f"no training recordings for condition {cond!r} in fold {i}")
            fold[cond] = fingerprint_centroid(members)
        folds.append(fold)
    return folds


def loro_nearest_centroid_predictions(fps: list[dict], conditions: list[str]) -> list[str]:
    """LORO nearest-centroid predictions under the frozen distance.

    Ties break toward the first condition in sorted order (deterministic;
    recorded here so no tie handling is invented post hoc downstream).
    """
    folds = loro_centroids(fps, conditions)
    preds = []
    for i, fold in enumerate(folds):
        best_cond, best_d = None, None
        for cond in sorted(fold):
            d = fingerprint_distance(fps[i], fold[cond])
            if best_d is None or d < best_d:
                best_cond, best_d = cond, d
        preds.append(best_cond)
    return preds


def _distance_summary(fps, conditions, half_pairs) -> dict:
    """Cross-condition pairs + within-recording split-half distances."""
    cross = [
        fingerprint_distance(fps[i], fps[j])
        for i in range(len(fps))
        for j in range(len(fps))
        if conditions[i] != conditions[j] and i < j
    ]
    # cross pairs above count each unordered control/blocked pair once;
    # for the two-condition corpus that is every control x blocked pair.
    within = [fingerprint_distance(h1, h2) for h1, h2 in half_pairs]
    median_cross = float(np.median(cross)) if cross else float("nan")
    median_within = float(np.median(within)) if within else float("nan")
    if np.isfinite(median_within) and median_within > 0:
        ratio = median_cross / median_within
    elif median_within == 0 and median_cross > 0:
        ratio = float("inf")
    else:
        ratio = float("nan")
    return {
        "median_cross": median_cross,
        "median_within": median_within,
        "ratio": float(ratio),
        "n_cross_pairs": len(cross),
        "n_within": len(within),
        "cross_distances": cross,
        "within_distances": within,
    }


def gate_b_result(res: dict) -> dict:
    """Gate G-B (PRIMARY, frozen): LORO accuracy >= 0.90 AND
    median cross-condition distance >= 2x median split-half distance.

    Fingerprints from full-model Viterbi labels in ``res``; split-half
    fingerprints from each temporal half decoded separately by the fixed
    full model (floor split, matching ``temporal_half_sequences``).
    Recording-level errors keep denominator 40 and count as failures.
    """
    recordings = res["recordings"]
    errors = list(res.get("errors", []))
    n_total = int(res.get("n_recordings_total", EXPECTED_N_RECORDINGS))
    fps = [fingerprint_from_labels(r["labels"], n_states=N_STATES, lag=1) for r in recordings]
    conditions = [r["condition"] for r in recordings]
    preds = loro_nearest_centroid_predictions(fps, conditions) if fps else []
    n_correct = sum(p == c for p, c in zip(preds, conditions))
    half_pairs = []
    for r in recordings:
        X = np.asarray(r["X"])
        half = X.shape[0] // 2
        lab1 = decode_hmm(res["model"], res["mean"], res["sd"], X[:half])
        lab2 = decode_hmm(res["model"], res["mean"], res["sd"], X[half:])
        half_pairs.append(
            (fingerprint_from_labels(lab1, n_states=N_STATES, lag=1),
             fingerprint_from_labels(lab2, n_states=N_STATES, lag=1))
        )
    dist = _distance_summary(fps, conditions, half_pairs)
    accuracy = n_correct / n_total if n_total else float("nan")
    passed = bool(
        np.isfinite(accuracy) and accuracy >= G_B_ACCURACY_THRESHOLD
        and np.isfinite(dist["median_cross"]) and np.isfinite(dist["median_within"])
        and dist["median_cross"] >= G_B_DISTANCE_RATIO * dist["median_within"]
    )
    return {
        "accuracy": float(accuracy),
        "n_correct": int(n_correct),
        "n_total": int(n_total),
        "n_recordings_used": len(recordings),
        "n_errors": len(errors),
        "errors": errors,
        "median_cross": dist["median_cross"],
        "median_within": dist["median_within"],
        "ratio": dist["ratio"],
        "n_cross_pairs": dist["n_cross_pairs"],
        "n_within": dist["n_within"],
        "cross_distances": dist["cross_distances"],
        "within_distances": dist["within_distances"],
        "pass": passed,
        "gate_a_pass": bool(res.get("gate_a_pass", False)),
        "predictions": [
            {"label": r["label"], "condition": r["condition"], "predicted": p,
             "correct": bool(p == r["condition"])}
            for r, p in zip(recordings, preds)
        ],
        "fingerprints": fps,
        "conditions": conditions,
    }


def band_fingerprint_from_bands(bands: np.ndarray, lag: int = BAND_LAG) -> dict:
    """Band fingerprint: 3-band occupancy + lag-``lag`` kernel pooled over cells."""
    bands = np.asarray(bands)
    counts = transition_counts(bands, n_bands=N_BANDS, lag=lag)
    occupancy = np.bincount(bands.ravel(), minlength=N_BANDS) / bands.size
    return {"occupancy": occupancy, "kernel": _row_normalise(counts), "counts": counts}


def exploratory_band_result(records: list) -> dict:
    """EXPLORATORY comparator ONLY: v1 band kernel at lag 10, same protocol.

    Per recording, bands use that recording's pooled tertiles (computed
    once over the full recording, so its half-kernels share one band
    definition, as in the v1 lag sweep). Cannot overturn the primary
    G-B verdict; reported in an appendix labelled exploratory.
    """
    fps, conditions, half_pairs = [], [], []
    for record in records:
        traces = np.asarray(record.traces, dtype=float)
        bands = band_indices(traces)
        fps.append(band_fingerprint_from_bands(bands, lag=BAND_LAG))
        conditions.append(record.condition)
        half = bands.shape[1] // 2
        half_pairs.append(
            (band_fingerprint_from_bands(bands[:, :half], lag=BAND_LAG),
             band_fingerprint_from_bands(bands[:, half:], lag=BAND_LAG))
        )
    preds = loro_nearest_centroid_predictions(fps, conditions) if fps else []
    n_correct = sum(p == c for p, c in zip(preds, conditions))
    dist = _distance_summary(fps, conditions, half_pairs)
    n_total = len(records)
    passed = bool(
        n_total and (n_correct / n_total) >= G_B_ACCURACY_THRESHOLD
        and np.isfinite(dist["median_cross"]) and np.isfinite(dist["median_within"])
        and dist["median_cross"] >= G_B_DISTANCE_RATIO * dist["median_within"]
    )
    return {
        "accuracy": float(n_correct / n_total) if n_total else float("nan"),
        "n_correct": int(n_correct),
        "n_total": int(n_total),
        "median_cross": dist["median_cross"],
        "median_within": dist["median_within"],
        "ratio": dist["ratio"],
        "n_cross_pairs": dist["n_cross_pairs"],
        "n_within": dist["n_within"],
        "pass": passed,
        "exploratory": True,
    }


def _ck_text(gc: dict) -> str:
    if np.isfinite(gc["ck"]):
        return v4.fmt(float(gc["ck"]))
    return (
        "undefined (zero pooled kernel row for state(s) "
        + ", ".join(str(s) for s in gc["degenerate_states"])
        + "; CK requires row-stochastic kernels)"
    )


def render_task3_markdown(res: dict) -> str:
    """Markdown section for docs/analysis-v5.md (pure function of ``res``)."""
    ga_ari = float(res["gate_a"]["ari"])
    gc1_ck = float(res["gate_c_tau1"]["ck"])
    gc2 = res["gate_c_tau2"]
    degener = res["degenerate_states"]

    ga_verdict = (
        f"ARI {v4.fmt(ga_ari)} >= {G_A_THRESHOLD} — **G-A PASSES**."
        if res["gate_a_pass"]
        else f"ARI {v4.fmt(ga_ari)} < {G_A_THRESHOLD} — **G-A FAILS**."
    )
    if res["gate_c_tau1_pass"]:
        gc_verdict = (
            f"CK at tau={TAU} is {v4.fmt(gc1_ck)} < {G_C_THRESHOLD} — "
            f"**G-C PASSES** at the primary tau={TAU} (no fallback evaluated)."
        )
    elif gc2 is not None and res["gate_c_pass"]:
        gc_verdict = (
            f"CK at tau={TAU} is {_ck_text(res['gate_c_tau1'])} "
            f"(fails, threshold < {G_C_THRESHOLD}); the single "
            f"pre-declared fallback tau={TAU_FALLBACK} gives CK "
            f"{v4.fmt(float(gc2['ck']))} < {G_C_THRESHOLD} — "
            f"**G-C PASSES** via the tau={TAU_FALLBACK} fallback."
        )
    else:
        gc2_line = (
            f"CK at fallback tau={TAU_FALLBACK} is {_ck_text(gc2)} "
            f"(threshold < {G_C_THRESHOLD}) — **G-C FAILS** at both "
            f"tau={TAU} and the tau={TAU_FALLBACK} fallback."
            if gc2 is not None
            else "no fallback result recorded — **G-C FAILS**."
        )
        gc_verdict = (
            f"CK at tau={TAU} is {_ck_text(res['gate_c_tau1'])} "
            f"(threshold < {G_C_THRESHOLD}); {gc2_line}"
        )

    degener_line = (
        f"**Degenerate state(s) (recorded gate failure): "
        f"{', '.join(str(s) for s in degener)}** — pooled lag-1 counts row "
        "is all zero (state never Viterbi-decoded with an outgoing pair); "
        f"denominator stays {res['n_recordings_total']}, no k reduction. "
        "G-C is undefined at those taus and fails."
        if degener
        else "No degenerate pooled state: every state is Viterbi-decoded "
        "with outgoing lag-1 pairs."
    )

    cfg = ", ".join(f"{k}={v}" for k, v in HMM_CONFIG.items())
    lines = [
        TASK3_MARKER,
        "",
        "**Scope label: toy-synthetic benchmark.** Synthetic-arm results "
        "benchmark *construction recovery under known ground truth*; "
        "toy-arm results additionally carry \"toy generator, not "
        "BETSE/biology\" labelling. Neither licenses biological claims "
        "about xenobots.",
        "",
        "## Method (v4 frozen pipeline unchanged)",
        "",
        f"- Features: the five invariant collective features "
        f"({', '.join(FEATURE_ORDER)}), **unsmoothed**, from per-cell "
        "z-scored traces (the v4 ``frame_features`` input contract; v4 "
        "files ship z-scored, synthetic files store raw voltage, so "
        "per-cell population z-scoring is applied per recording first).",
        f"- Model A: GaussianHMM({cfg}) trained by EM on all recordings "
        f"pooled as independent sequences (pooled standardisation inside "
        f"`train_hmm`, stored with the model). Recordings used: "
        f"{res['n_recordings_used']}/{res['n_recordings_total']}; pooled "
        f"frames: {res['pooled_frames']}.",
        "- Decoding: Viterbi (`predict`) per recording. No macrostates.",
        "- Pooled kernel: lag-1 Viterbi transition counts counted within "
        "each recording only and summed over recordings (no "
        "cross-recording transitions), row-normalised.",
        f"- Gate G-A (>= {G_A_THRESHOLD}): model B trained via "
        f"`train_hmm` on pooled temporal half-1 sequences (own pooled "
        f"standardisation); each recording's half-2 frames decoded with "
        f"A and with B; ARI over all pooled half-2 frames "
        f"(half-1 n={res['gate_a']['n_half1']}, "
        f"half-2 n={res['gate_a']['n_half2']}).",
        f"- Gate G-C (< {G_C_THRESHOLD}): pooled CK error "
        f"||P(1)^2 - P(2)||_inf on Viterbi sequences; the single "
        f"pre-declared fallback tau={TAU_FALLBACK} "
        f"(||P(2)^2 - P(4)||_inf) is evaluated once, only if tau=1 fails.",
        "- Leakage disclosure: pooled standardisation/training of model "
        "A includes all frames (including halves later used for "
        "fingerprints); G-A's refit protocol bounds it. Features are "
        "unsmoothed, so no frame averages across the half boundary.",
        "",
        "## Gate verdicts (Task 3)",
        "",
        f"- **Gate G-A:** {ga_verdict} (ARI = {v4.fmt(ga_ari)}; threshold "
        f">= {G_A_THRESHOLD}; half-1 n={res['gate_a']['n_half1']}, "
        f"half-2 n={res['gate_a']['n_half2']}).",
        f"- **Gate G-C:** {gc_verdict} (tau=1 CK = "
        f"{_ck_text(res['gate_c_tau1'])}; threshold < {G_C_THRESHOLD}).",
        f"- {degener_line}",
        "- G-C caveat (carried from v4): a CK pass on Viterbi-decoded "
        "sequences is weak evidence — HMM-decoded kernels are sticky "
        "(high self-transition mass), which makes ||P(1)^2 − P(2)|| small "
        "almost regardless of true Markovianity of the underlying "
        "process. G-C is reported, not a primary positive-claim gate.",
        "",
        "## Pooled fit diagnostics",
        "",
    ]
    lines += v4._monitor_lines(
        "Model A (full pooled fit) EM convergence",
        res["monitor"],
        res["pooled_frames"],
    )
    lines += v4._monitor_lines(
        "Model B (half-1 refit, G-A) EM convergence",
        res["monitor_b"],
        int(res["gate_a"]["n_half1"]),
    )
    lines += [
        f"- State occupancy (pooled Viterbi frames, states "
        f"0..{N_STATES - 1}): "
        f"{'/'.join(str(int(s)) for s in res['occupancy'])} "
        f"(sum {int(res['occupancy'].sum())}); fractions "
        f"{'/'.join(v4.fmt(float(v)) for v in res['occupancy'] / res['pooled_frames'])}.",
        f"- G-A half-2 occupancy under A: "
        f"{'/'.join(str(int(s)) for s in res['gate_a']['occupancy_a_half2'])}; "
        f"under B: "
        f"{'/'.join(str(int(s)) for s in res['gate_a']['occupancy_b_half2'])}.",
        "- Pooled mean/std (model A standardisation):",
        "",
        "| feature | pooled mean | pooled sd |",
        "|---|---|---|",
    ]
    for name, mean, sd in zip(FEATURE_ORDER, res["mean"], res["sd"]):
        lines.append(f"| {name} | {v4.fmt(float(mean))} | {v4.fmt(float(sd))} |")
    lines += [
        "",
        "- Model A emission means (standardised space, rows = states "
        f"0..{N_STATES - 1}):",
        "",
        "| " + " | ".join(FEATURE_ORDER) + " |",
        "|" + "---|" * len(FEATURE_ORDER),
    ]
    lines += v4._matrix_rows(np.asarray(res["model"].means_, dtype=float))
    lines += [
        "",
        "- Model A learned transition matrix (rows = from-state):",
        "",
        "| " + " | ".join(f"to {j}" for j in range(N_STATES)) + " |",
        "|" + "---|" * N_STATES,
    ]
    lines += v4._matrix_rows(np.asarray(res["model"].transmat_, dtype=float))
    lines += [
        "",
        "## Pooled kernel (lag-1 Viterbi)",
        "",
        f"Pooled lag-1 empirical kernel P(1) (rows = from-state "
        f"0..{N_STATES - 1}; an all-zero row marks a degenerate state):",
        "",
        "| " + " | ".join(f"to {j}" for j in range(N_STATES)) + " |",
        "|" + "---|" * N_STATES,
    ]
    lines += v4._matrix_rows(res["P_pool"])
    lines += [
        "",
        "Pooled lag-1 counts (summed within recordings):",
        "",
        "| " + " | ".join(f"to {j}" for j in range(N_STATES)) + " |",
        "|" + "---|" * N_STATES,
    ]
    lines += v4._counts_rows(res["counts_pool"])
    lines += [
        "",
        f"- Stationary distribution of P(1): "
        f"{'/'.join(v4.fmt(float(v)) for v in res['stationary'])}.",
        "",
        "## Gate G-C detail",
        "",
        f"- tau=1: CK = {_ck_text(res['gate_c_tau1'])} "
        f"(threshold < {G_C_THRESHOLD}); "
        f"P(1)^2 vs directly estimated P(2).",
    ]
    if gc2 is not None:
        lines += [
            f"- tau=2 fallback (evaluated once, "
            f"{'passes' if np.isfinite(gc2['ck']) and float(gc2['ck']) < G_C_THRESHOLD else 'fails'}): "
            f"CK = {_ck_text(gc2)} (threshold < {G_C_THRESHOLD}); "
            f"P(2)^2 vs directly estimated P(4). No other tau was tried.",
            "",
            "P(2) (pooled lag-2 empirical kernel):",
            "",
            "| " + " | ".join(f"to {j}" for j in range(N_STATES)) + " |",
            "|" + "---|" * N_STATES,
        ]
        lines += v4._matrix_rows(gc2["P_tau"])
        lines += [
            "",
            "P(4) (pooled lag-4 empirical kernel):",
            "",
            "| " + " | ".join(f"to {j}" for j in range(N_STATES)) + " |",
            "|" + "---|" * N_STATES,
        ]
        lines += v4._matrix_rows(gc2["P_2tau"])
    lines += [
        "",
        "## Per-recording record",
        "",
        "| recording | condition | seed | cells | frames | error |",
        "|---|---|---|---|---|---|",
    ]
    err_by_label = {e["label"]: e["error"] for e in res["errors"]}
    by_label = {r["label"]: r for r in res["recordings"]}
    for condition, seed in EXPECTED_RECORDINGS:
        label = f"{condition}_{seed}"
        if label in err_by_label:
            lines.append(
                f"| {label} | {condition} | {seed} | — | — | {err_by_label[label]} |"
            )
        else:
            r = by_label[label]
            lines.append(
                f"| {label} | {condition} | {seed} | {r['n_cells']} | "
                f"{r['n_frames']} | |"
            )
    lines += [
        "",
        f"Recordings entering the pooled fit: {res['n_recordings_used']}/"
        f"{res['n_recordings_total']} (recording-level errors recorded "
        f"above, denominator {res['n_recordings_total']}). Pooled frames: "
        f"{res['pooled_frames']}.",
        "",
        f"Task 3 outcome (toy-synthetic benchmark): G-A "
        f"{'PASS' if res['gate_a_pass'] else 'FAIL'} "
        f"(ARI {v4.fmt(ga_ari)} vs >= {G_A_THRESHOLD}); G-C "
        f"{'PASS' if res['gate_c_pass'] else 'FAIL'} "
        f"(tau=1 CK {_ck_text(res['gate_c_tau1'])}"
        + (f"; fallback tau=2 CK {_ck_text(gc2)}" if gc2 is not None else "")
        + f" vs < {G_C_THRESHOLD}); degenerate states: "
        + (", ".join(str(s) for s in degener) if degener else "none")
        + ". No parameters were tuned to pass.",
        "",
    ]
    return "\n".join(lines)


def render_task4_markdown(gb: dict, expl: dict) -> str:
    """Markdown section for Task 4 (pure function of ``gb``/``expl``)."""
    verdict = "G-B PASSES (both frozen conditions met)" if gb["pass"] else "G-B FAILS"
    expl_verdict = (
        "meets the same two numerical thresholds (exploratory only; does not change the primary verdict)"
        if expl.get("pass")
        else "does not meet the same two numerical thresholds (exploratory only; does not change the primary verdict)"
    )
    lines = [
        TASK4_MARKER,
        "",
        "**Scope label: toy-synthetic benchmark.** Synthetic-arm results benchmark *construction recovery under known ground truth*; toy-arm results additionally carry \"toy generator, not BETSE/biology\" labelling. Neither licenses biological claims about xenobots.",
        "",
        "## Method (frozen definition, no tuning after seeing numbers)",
        "",
        f"- Fingerprint per recording: HMM occupancy ({N_STATES}) + lag-1 kernel ({N_STATES}x{N_STATES}) from full-model (model A) Viterbi labels; a state never left in a recording keeps an all-zero kernel row. Distance d = L1(occupancy) + L1(kernel).",
        f"- Gate G-B (PRIMARY): leave-one-recording-out nearest-centroid accuracy (centroids from training folds ONLY, 19 own-condition + 20 other-condition recordings per fold; fingerprint model itself pooled-unsupervised, disclosed) >= {G_B_ACCURACY_THRESHOLD}, AND median cross-condition fingerprint distance >= {G_B_DISTANCE_RATIO}x median within-condition split-half distance. Both required. Ties break toward the first condition in sorted order.",
        "- Cross-condition distances: every unordered control x blocked fingerprint pair. Within-condition split-half distances: per recording, distance between its temporal-half fingerprints (floor split), each half decoded separately by the fixed full model A.",
        f"- Denominator: {gb['n_total']} recordings; recordings used: {gb['n_recordings_used']}; recording-level errors: {gb['n_errors']} (counted as failures, listed below if any).",
        "- Leakage disclosure (carried forward): pooled standardisation/training of model A includes all frames (including halves later used for fingerprints); G-A's refit protocol bounds it. LORO centroids exclude the held-out recording.",
        "",
        "## Gate G-B verdict (primary)",
        "",
        "| Quantity | Value | Frozen threshold |",
        "|---|---|---|",
        f"| LORO nearest-centroid accuracy | {v4.fmt(float(gb['accuracy']))} ({gb['n_correct']}/{gb['n_total']}) | >= {G_B_ACCURACY_THRESHOLD} |",
        f"| Median cross-condition fingerprint distance (n={gb['n_cross_pairs']} pairs) | {v4.fmt(float(gb['median_cross']))} | >= {G_B_DISTANCE_RATIO}x median within |",
        f"| Median within-condition split-half distance (n={gb['n_within']}) | {v4.fmt(float(gb['median_within']))} | (baseline) |",
        f"| Ratio (cross / within) | {v4.fmt(float(gb['ratio']))} | >= {G_B_DISTANCE_RATIO} |",
        "",
        f"**{verdict}.** Accuracy = {v4.fmt(float(gb['accuracy']))} ({gb['n_correct']}/{gb['n_total']}); median cross-condition distance = {v4.fmt(float(gb['median_cross']))}; median within-condition split-half distance = {v4.fmt(float(gb['median_within']))}; ratio = {v4.fmt(float(gb['ratio']))}. Primary positive additionally requires G0 + G-A, recorded in the Task 2/3 sections above.",
        "",
        "## Arm V (secondary, Varley behaviour) — skipped-by-audit",
        "",
        "**Arm V is skipped-by-audit and was not run.** The Task 1 audit (`docs/analysis-v5-audit.md`, Arm V section) froze no per-bot behaviour metric: no speed/velocity/displacement/trajectory column exists in the Varley supplement (`results.zip` headers inventoried there) or paper, and the supplement ships no raw movies or trajectories from which one could be derived. No proxy metric was invented here; Arm V is recorded as not executable, not as a null correlation.",
        "",
        "## Appendix — exploratory comparator (cannot overturn primary verdict)",
        "",
        f"**Exploratory only.** v1 band-kernel fingerprint at lag {BAND_LAG} (per-recording pooled tertiles over the full recording; {N_BANDS}-band occupancy + lag-{BAND_LAG} kernel pooled over cells; temporal halves share the full-recording band definition), evaluated under the identical LORO nearest-centroid / cross-vs-split-half protocol. This comparator is labelled exploratory and cannot overturn the primary G-B verdict above, in either direction.",
        "",
        f"- Exploratory LORO accuracy: {v4.fmt(float(expl['accuracy']))} ({expl['n_correct']}/{expl['n_total']}).",
        f"- Exploratory median cross-condition distance: {v4.fmt(float(expl['median_cross']))} (n={expl['n_cross_pairs']} pairs); median within-condition split-half distance: {v4.fmt(float(expl['median_within']))} (n={expl['n_within']}); ratio: {v4.fmt(float(expl['ratio']))}.",
        f"- Exploratory comparator {expl_verdict}; primary verdict unchanged.",
        "",
        "## Per-recording LORO predictions (primary)",
        "",
        "| recording | true condition | predicted | correct |",
        "|---|---|---|---|",
    ]
    for p in gb.get("predictions", []):
        lines.append(
            f"| {p['label']} | {p['condition']} | {p['predicted']} | {'yes' if p['correct'] else 'no'} |"
        )
    for e in gb.get("errors", []):
        lines.append(f"| {e['label']} | — | — (error, counted as failure) | no |")
    lines += [
        "",
        f"Task 4 outcome (toy-synthetic benchmark): G-B {'PASS' if gb['pass'] else 'FAIL'} "
        f"(accuracy {v4.fmt(float(gb['accuracy']))} vs >= {G_B_ACCURACY_THRESHOLD}; "
        f"ratio {v4.fmt(float(gb['ratio']))} vs >= {G_B_DISTANCE_RATIO}); "
        f"Arm V skipped-by-audit; exploratory band comparator accuracy "
        f"{v4.fmt(float(expl['accuracy']))} (labelled exploratory, cannot overturn). No parameters were tuned to pass.",
        "",
    ]
    return "\n".join(lines)


def append_task4_section(gb: dict, expl: dict, doc_path: Path = DOC_PATH) -> bool:
    """Append the Task 4 section to ``doc_path`` once. Returns True if appended."""
    text = doc_path.read_text(encoding="utf-8")
    if TASK4_MARKER in text:
        return False
    section = render_task4_markdown(gb, expl)
    if not text.endswith("\n"):
        text += "\n"
    doc_path.write_text(text + "\n" + section, encoding="utf-8")
    return True


def append_task3_section(res: dict, doc_path: Path = DOC_PATH) -> bool:
    """Append the Task 3 section to ``doc_path`` once. Returns True if appended."""
    text = doc_path.read_text(encoding="utf-8")
    if TASK3_MARKER in text:
        return False
    section = render_task3_markdown(res)
    if not text.endswith("\n"):
        text += "\n"
    doc_path.write_text(text + "\n" + section, encoding="utf-8")
    return True


def main() -> None:
    records = load_corpus()
    result = g0_result(records)
    print(f"recordings: {len(records)}")
    for cond, mean_corr in result["per_condition_mean_pairwise_corr"].items():
        print(f"  {cond}: mean pairwise corr = {mean_corr:.4f}")
    print(f"G0 contrast = {result['contrast']:.4f} (threshold {G0_THRESHOLD})")
    print("G0 verdict:", "PASS" if result["pass"] else "FAIL")

    res = run_hmm_analysis()
    appended = append_task3_section(res)
    ga = float(res["gate_a"]["ari"])
    print(
        f"Task 3: {res['n_recordings_used']}/{res['n_recordings_total']} "
        f"recordings, {res['pooled_frames']} pooled frames; "
        f"G-A ARI {ga:.4f} ({'PASS' if res['gate_a_pass'] else 'FAIL'}), "
        f"G-C tau={TAU} CK {v4.fmt(float(res['gate_c_tau1']['ck']))} "
        f"({'PASS' if res['gate_c_tau1_pass'] else 'FAIL'}"
        + (
            f", fallback tau={TAU_FALLBACK} CK "
            f"{v4.fmt(float(res['gate_c_tau2']['ck']))} "
            f"({'PASS' if res['gate_c_pass'] else 'FAIL'})"
            if res["gate_c_tau2"] is not None
            else ""
        )
        + f"); degenerate states {res['degenerate_states']}; "
        f"model A converged={res['monitor']['converged']} "
        f"iters={res['monitor']['n_iter_run']}; "
        f"doc section {'appended to' if appended else 'already present in'} "
        f"{DOC_PATH}"
    )

    gb = gate_b_result(res)
    expl = exploratory_band_result(records)
    appended4 = append_task4_section(gb, expl)
    print(
        f"Task 4: G-B accuracy {gb['accuracy']:.4f} "
        f"({gb['n_correct']}/{gb['n_total']}, threshold >= {G_B_ACCURACY_THRESHOLD}), "
        f"median cross {gb['median_cross']:.4f} (n={gb['n_cross_pairs']}), "
        f"median within split-half {gb['median_within']:.4f} (n={gb['n_within']}), "
        f"ratio {gb['ratio']:.4f} (threshold >= {G_B_DISTANCE_RATIO}); "
        f"G-B {'PASS' if gb['pass'] else 'FAIL'}; "
        f"Arm V skipped-by-audit; "
        f"exploratory band lag-{BAND_LAG} accuracy {expl['accuracy']:.4f}; "
        f"doc section {'appended to' if appended4 else 'already present in'} {DOC_PATH}"
    )


if __name__ == "__main__":
    main()
