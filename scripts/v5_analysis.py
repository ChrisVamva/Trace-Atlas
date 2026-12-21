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
from trace_atlas.collective import frame_features  # noqa: E402
from trace_atlas.hmm_states import HMM_CONFIG  # noqa: E402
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

# Frozen roster (pre-registered denominator = 40): a missing/failed file is
# recorded as a recording-level error, never a silently smaller denominator.
EXPECTED_RECORDINGS = tuple(
    [("control", seed) for seed in CONTROL_SEEDS]
    + [("blocked", seed) for seed in BLOCKED_SEEDS]
)
EXPECTED_N_RECORDINGS = len(EXPECTED_RECORDINGS)  # 40


def load_corpus(corpus_dir: Path = CORPUS_DIR) -> list[Recording]:
    """Load every *.npz recording (control first, then blocked, by seed)."""
    records: list[Recording] = []
    for path in sorted(corpus_dir.glob("*.npz")):
        with np.load(path) as data:
            records.append(
                Recording(
                    traces=data["traces"],
                    condition=str(data["condition"]),
                    seed=int(data["seed"]),
                )
            )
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


if __name__ == "__main__":
    main()
