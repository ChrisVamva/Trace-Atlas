"""v3 shared codebook: pooled codebook + Gates G-A and G-C (Task 2).

Pre-registered parameters (docs/superpowers/plans/2026-12-21-v3-shared-codebook.md,
frozen at BASE b935717; nothing below is tuned on the output):

  - features: the five invariant collective features, centred-smoothed
    (window=5) per bot on the full recording (smoothed_features)
  - one shared codebook: pooled standardisation, k-means k=6, seed=0,
    n_init=8 (fit_codebook), fit on all frames of all 28 bots
  - pooled kernel: lag-tau transitions counted WITHIN each bot only and
    summed over bots (no cross-bot transitions); primary tau=5
  - macrostates: spectral lumping of the pooled lag-5 kernel into 3
    (macrostates, seed 0)
  - Gate G-A (>= 0.80): temporal halves per bot of the smoothed series;
    pool half-1 frames -> codebook B (own standardisation inside
    fit_codebook); assign pooled half-2 frames with the full codebook A
    and with B; ARI between the two labellings.
  - Gate G-C (< 0.15): pooled microstate Chapman-Kolmogorov error
    ||P(tau)^2 - P(2 tau)||_inf at tau=5; if that fails, the single
    pre-declared fallback tau=10 is evaluated once (||P(10)^2 - P(20)||).

Leakage disclosure: the shared codebook (standardisation + centroids) is
fit on all frames, including the halves later used for fingerprints
(Task 3); Gate G-A bounds that leakage by refitting on half-1 only.
Smoothing is centred on the full recording before any half-split, so
frames near the split boundary average across it (disclosed, not hidden).

All 28 bots enter; a bot-level error is recorded with denominator 28 and
the bot is excluded from the pooled fit. Raw .npz files stay in
data/raw/ (gitignored); regenerate them with scripts/fetch_calcium.py.
This script writes only derived aggregates to docs/analysis-v3.md.

Importable surface for Task 3 (no pickle artefacts):
  load_bot_features, fit_full_codebook, assign_all_bots, pooled_counts,
  pooled_kernel, temporal_halves, gate_a, gate_c, run_analysis, main
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from trace_atlas.calcium import kernel_from_counts  # noqa: E402
from trace_atlas.collective import smoothed_features  # noqa: E402
from trace_atlas.kernel import stationary_distribution  # noqa: E402
from trace_atlas.microstates import (  # noqa: E402
    adjusted_rand_index,
    assign_codebook,
    chapman_kolmogorov_error,
    fit_codebook,
    macrostates,
)

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw" / "calcium_data"
OUT = ROOT / "docs" / "analysis-v3.md"

CITATION = (
    "Varley, Pai, Grasso, Lunshof, Levin & Bongard (2025), "
    "Identification of brain-like complex information architectures in "
    "embryonic tissue of Xenopus laevis organoids, Communicative & "
    "Integrative Biology. DOI 10.1080/19420889.2025.2568307 (PMC12520083)."
)

WINDOW = 5
K_MICRO = 6
N_MACRO = 3
SEED = 0
N_INIT = 8
TAU = 5
TAU_FALLBACK = 10
G_A_THRESHOLD = 0.80
G_C_THRESHOLD = 0.15

# Frozen roster (pre-registered denominator): a missing .npz is recorded
# as a bot-level error for that label, never a silently smaller denominator.
EXPECTED_LABELS = (
    "01", "02", "03", "04", "05", "06", "07", "08", "09", "10",
    "11", "12", "13", "14", "16", "17", "18", "19", "20", "21",
    "22", "24", "26", "27", "29", "30", "31", "32",
)
EXPECTED_N_BOTS = len(EXPECTED_LABELS)  # 28

FEATURE_ORDER = (
    "mean_signal",
    "active_fraction",
    "rss",
    "participation_ratio",
    "std_signal",
)


def load_bot_features(
    raw_dir: Path = RAW_DIR,
) -> tuple[list[dict], list[dict]]:
    """Smoothed per-frame features for every bot under ``raw_dir``.

    Returns ``(bots, errors)``. Each bot is a dict with ``label``,
    ``n_cells``, ``n_frames`` and ``X`` (n_frames x 5, unstandardised
    smoothed features in FEATURE_ORDER). A bot whose file fails to load
    or featurise appears in ``errors`` instead, with denominator 28.
    """
    files = sorted(Path(raw_dir).glob("xenobot_series_*.npz"))
    if not files:
        raise SystemExit(f"no raw series under {raw_dir}; run fetch_calcium.py")
    bots: list[dict] = []
    errors: list[dict] = []
    seen_labels = {
        p.stem.replace("xenobot_series_", "") for p in files
    }
    for label in EXPECTED_LABELS:
        if label not in seen_labels:
            errors.append(
                {
                    "label": label,
                    "error": f"FileNotFoundError: xenobot_series_{label}.npz "
                    f"missing under {raw_dir}",
                }
            )
    for path in files:
        label = path.stem.replace("xenobot_series_", "")
        try:
            with np.load(path) as z:
                traces = z[z.files[0]]
            if traces.ndim != 2 or traces.shape[0] == 0 or traces.shape[1] == 0:
                raise ValueError(f"{path.name}: expected non-empty 2D, got {traces.shape}")
            feats = smoothed_features(traces, window=WINDOW)
            X = np.column_stack([feats[name] for name in FEATURE_ORDER])
            bots.append(
                {
                    "label": label,
                    "n_cells": int(traces.shape[0]),
                    "n_frames": int(traces.shape[1]),
                    "X": X,
                }
            )
        except Exception as exc:  # per-bot failure stays visible, denominator 28
            errors.append({"label": label, "error": f"{type(exc).__name__}: {exc}"})
    return bots, errors


def fit_full_codebook(bots: list[dict], k: int = K_MICRO) -> dict[str, np.ndarray]:
    """Shared codebook A fit on the pooled frames of ``bots``."""
    X = np.vstack([bot["X"] for bot in bots])
    return fit_codebook(X, k=k, seed=SEED, n_init=N_INIT)


def assign_all_bots(
    bots: list[dict], codebook: dict[str, np.ndarray]
) -> list[np.ndarray]:
    """Shared-codebook label sequence per bot, in bot order."""
    return [assign_codebook(bot["X"], codebook) for bot in bots]


def pooled_counts(
    labels_by_bot: list[np.ndarray], k: int, lag: int
) -> np.ndarray:
    """Lag-``lag`` transition counts summed within bots (never across)."""
    if lag < 1:
        raise ValueError(f"lag={lag} must be >= 1")
    counts = np.zeros((k, k), dtype=int)
    for labels in labels_by_bot:
        labels = np.asarray(labels)
        if labels.ndim != 1 or labels.size == 0:
            raise ValueError("each bot's labels must be a non-empty 1D sequence")
        if lag >= labels.size:
            raise ValueError(f"lag={lag} must be < n_frames={labels.size}")
        if labels.min() < 0 or labels.max() >= k:
            raise ValueError(
                f"labels out of range [0, {k}): "
                f"min={labels.min()}, max={labels.max()}"
            )
        np.add.at(counts, (labels[:-lag], labels[lag:]), 1)
    return counts


def pooled_kernel(
    labels_by_bot: list[np.ndarray], k: int, lag: int
) -> tuple[np.ndarray, np.ndarray]:
    """Row-normalised pooled kernel and its counts at ``lag``."""
    counts = pooled_counts(labels_by_bot, k, lag)
    totals = counts.sum(axis=1)
    if (totals == 0).any():
        stranded = np.flatnonzero(totals == 0).tolist()
        raise ValueError(
            f"state(s) {stranded} have no outgoing lag={lag} pairs in the pooled counts"
        )
    return kernel_from_counts(counts), counts


def temporal_halves(bots: list[dict]) -> tuple[np.ndarray, np.ndarray]:
    """Pooled (half-1, half-2) frames: per-bot floor temporal halves."""
    half1 = np.vstack([bot["X"][: bot["X"].shape[0] // 2] for bot in bots])
    half2 = np.vstack([bot["X"][bot["X"].shape[0] // 2 :] for bot in bots])
    return half1, half2


def gate_a(
    bots: list[dict],
    codebook_full: dict[str, np.ndarray],
    k: int = K_MICRO,
) -> dict:
    """Gate G-A: half-1 codebook B vs full codebook A on half-2 frames."""
    half1, half2 = temporal_halves(bots)
    codebook_b = fit_codebook(half1, k=k, seed=SEED, n_init=N_INIT)
    labels_a = assign_codebook(half2, codebook_full)
    labels_b = assign_codebook(half2, codebook_b)
    return {
        "ari": adjusted_rand_index(labels_a, labels_b),
        "n_half1": int(half1.shape[0]),
        "n_half2": int(half2.shape[0]),
        "codebook_b": codebook_b,
        "labels_a_half2": labels_a,
        "labels_b_half2": labels_b,
    }


def gate_c(
    labels_by_bot: list[np.ndarray], tau: int, k: int = K_MICRO
) -> dict:
    """Pooled microstate CK error ||P(tau)^2 - P(2 tau)||_inf at ``tau``."""
    P_tau, counts_tau = pooled_kernel(labels_by_bot, k, lag=tau)
    P_2tau, counts_2tau = pooled_kernel(labels_by_bot, k, lag=2 * tau)
    return {
        "tau": int(tau),
        "ck": chapman_kolmogorov_error(P_tau, P_2tau, 2),
        "P_tau": P_tau,
        "P_2tau": P_2tau,
        "counts_tau": counts_tau,
        "counts_2tau": counts_2tau,
    }


def run_analysis(raw_dir: Path = RAW_DIR) -> dict:
    """Full Task 2 analysis as a plain dict (no file I/O beyond loading)."""
    bots, errors = load_bot_features(raw_dir)
    n_bots_total = len(bots) + len(errors)
    if n_bots_total != EXPECTED_N_BOTS:
        raise ValueError(
            f"denominator drift: {n_bots_total} bot entr(ies) "
            f"(bots + errors) vs frozen roster of {EXPECTED_N_BOTS}"
        )
    codebook = fit_full_codebook(bots)
    labels_by_bot = assign_all_bots(bots, codebook)
    pooled_labels = np.concatenate(labels_by_bot)
    cluster_sizes = np.bincount(pooled_labels, minlength=K_MICRO)

    gc5 = gate_c(labels_by_bot, tau=TAU)
    P_pool = gc5["P_tau"]
    stationary = stationary_distribution(P_pool)
    macros = macrostates(P_pool, n_macro=N_MACRO, seed=SEED)
    macro_frame_sizes = np.bincount(macros[pooled_labels], minlength=N_MACRO)
    macro_cluster_sizes = [
        np.flatnonzero(macros == m).tolist() for m in range(N_MACRO)
    ]

    ga = gate_a(bots, codebook)
    ga_pass = bool(ga["ari"] >= G_A_THRESHOLD)
    gc5_pass = bool(gc5["ck"] < G_C_THRESHOLD)

    gc10 = None
    gc_pass_tau = None
    if gc5_pass:
        gc_pass_tau = TAU
    else:
        # Single pre-declared fallback, evaluated once.
        gc10 = gate_c(labels_by_bot, tau=TAU_FALLBACK)
        if gc10["ck"] < G_C_THRESHOLD:
            gc_pass_tau = TAU_FALLBACK

    return {
        "bots": [
            {
                "label": bot["label"],
                "n_cells": bot["n_cells"],
                "n_frames": bot["n_frames"],
                "labels": labels,
            }
            for bot, labels in zip(bots, labels_by_bot)
        ],
        "errors": errors,
        "n_bots_total": n_bots_total,
        "n_bots_used": len(bots),
        "pooled_frames": int(pooled_labels.size),
        "codebook": codebook,
        "labels_by_bot": labels_by_bot,
        "cluster_sizes": cluster_sizes,
        "P_pool": P_pool,
        "counts_pool": gc5["counts_tau"],
        "stationary": stationary,
        "macros": macros,
        "macro_frame_sizes": macro_frame_sizes,
        "macro_cluster_sizes": macro_cluster_sizes,
        "gate_a": ga,
        "gate_a_pass": ga_pass,
        "gate_c_tau5": gc5,
        "gate_c_tau5_pass": gc5_pass,
        "gate_c_tau10": gc10,
        "gate_c_pass_tau": gc_pass_tau,
        "gate_c_pass": gc_pass_tau is not None,
    }


def fmt(value: float) -> str:
    if np.isnan(value):
        return "—"
    return f"{value:.4f}"


def _matrix_rows(M: np.ndarray) -> list[str]:
    return ["| " + " | ".join(fmt(float(v)) for v in row) + " |" for row in M]


def render_markdown(res: dict) -> str:
    ga_ari = float(res["gate_a"]["ari"])
    gc5_ck = float(res["gate_c_tau5"]["ck"])
    gc10 = res["gate_c_tau10"]
    both_pass = res["gate_a_pass"] and res["gate_c_pass"]

    if res["gate_a_pass"]:
        ga_verdict = f"ARI {fmt(ga_ari)} >= {G_A_THRESHOLD} — **G-A PASSES**."
    else:
        ga_verdict = f"ARI {fmt(ga_ari)} < {G_A_THRESHOLD} — **G-A FAILS**."

    if res["gate_c_tau5_pass"]:
        gc_verdict = (
            f"CK at tau={TAU} is {fmt(gc5_ck)} < {G_C_THRESHOLD} — "
            f"**G-C PASSES** at the primary tau={TAU} (no fallback evaluated)."
        )
    elif gc10 is not None and res["gate_c_pass"]:
        gc_verdict = (
            f"CK at tau={TAU} is {fmt(gc5_ck)} >= {G_C_THRESHOLD} (fails); "
            f"the single pre-declared fallback tau={TAU_FALLBACK} gives CK "
            f"{fmt(float(gc10['ck']))} < {G_C_THRESHOLD} — "
            f"**G-C PASSES** via the tau={TAU_FALLBACK} fallback."
        )
    else:
        gc10_line = (
            f"CK at fallback tau={TAU_FALLBACK} is "
            f"{fmt(float(gc10['ck']))} >= {G_C_THRESHOLD} — "
            "**G-C FAILS** at both tau=5 and the tau=10 fallback."
            if gc10 is not None
            else "no fallback result recorded — **G-C FAILS**."
        )
        gc_verdict = f"CK at tau={TAU} is {fmt(gc5_ck)} >= {G_C_THRESHOLD}; {gc10_line}"

    if both_pass:
        task_next = (
            "Both Task 2 gates pass; proceed to Task 3 (fingerprints + Gate "
            "G-B). Task 4 remains conditional on G-B."
        )
    else:
        task_next = (
            "At least one Task 2 gate fails; per the plan Task 3+ are "
            "cancelled and Task 5 documents the negative result. This "
            "record stands as computed; no parameters were tuned to pass."
        )

    lines = [
        "# v3 shared codebook (Task 2: pooled codebook + Gates G-A and G-C)",
        "",
        f"Source: {CITATION} Raw series in gitignored `data/raw/`; "
        "this doc holds only derived aggregates. CC BY-NC.",
        "",
        "## Method (pre-registered, frozen at BASE b935717)",
        "",
        f"- Features: the five invariant collective features "
        f"({', '.join(FEATURE_ORDER)}), centred-smoothed per bot on the "
        f"full recording (window={WINDOW}, edge-shrunk).",
        f"- Shared codebook A: pooled standardisation over all smoothed "
        f"frames, k-means k={K_MICRO}, seed={SEED}, n_init={N_INIT}. "
        f"Bots used: {res['n_bots_used']}/{res['n_bots_total']}; pooled "
        f"frames: {res['pooled_frames']}.",
        f"- Pooled kernel: lag-{TAU} transitions counted within each bot "
        f"only and summed over bots (no cross-bot transitions), "
        f"row-normalised. Macrostates: `macrostates(P_pool, {N_MACRO})`, "
        f"seed={SEED}, from the pooled lag-{TAU} kernel.",
        f"- Gate G-A (>= {G_A_THRESHOLD}): per-bot temporal halves of the "
        f"smoothed series; pooled half-1 frames -> codebook B (own pooled "
        f"standardisation inside `fit_codebook`); pooled half-2 frames "
        f"assigned by A and by B; ARI between the two labellings "
        f"(half-1 n={res['gate_a']['n_half1']}, half-2 "
        f"n={res['gate_a']['n_half2']}).",
        f"- Gate G-C (< {G_C_THRESHOLD}): pooled microstate CK error "
        f"||P(tau)^2 - P(2tau)||_inf at tau={TAU}; the single "
        f"pre-declared fallback tau={TAU_FALLBACK} is evaluated once, "
        f"only if tau={TAU} fails.",
        "- Leakage disclosure: standardisation and codebook A are fit on "
        "all frames (including halves used later for G-B fingerprints); "
        "G-A bounds this by refitting on half-1 only. Centred smoothing "
        "on the full recording means frames at the half boundary average "
        "across it (disclosed, not hidden).",
        "",
        "## Gate verdicts (Task 2)",
        "",
        f"- **Gate G-A:** {ga_verdict} (ARI = {fmt(ga_ari)}; threshold "
        f">= {G_A_THRESHOLD}; half-1 n={res['gate_a']['n_half1']}, "
        f"half-2 n={res['gate_a']['n_half2']}).",
        f"- **Gate G-C:** {gc_verdict} (tau={TAU} CK = {fmt(gc5_ck)}; "
        f"threshold < {G_C_THRESHOLD}).",
        f"- Next step: {task_next}",
        "",
        "## Pooled codebook",
        "",
        f"- Pooled frames: {res['pooled_frames']} from "
        f"{res['n_bots_used']}/{res['n_bots_total']} bots.",
        f"- Cluster sizes (microstates 0..{K_MICRO - 1}): "
        f"{'/'.join(str(int(s)) for s in res['cluster_sizes'])}.",
        "- Pooled mean/std (codebook standardisation):",
        "",
        "| feature | pooled mean | pooled sd |",
        "|---|---|---|",
    ]
    for name, mean, sd in zip(
        FEATURE_ORDER, res["codebook"]["mean"], res["codebook"]["sd"]
    ):
        lines.append(f"| {name} | {fmt(float(mean))} | {fmt(float(sd))} |")
    lines += [
        "",
        "- Centroids (standardised space, rows = microstates 0.."
        f"{K_MICRO - 1}):",
        "",
        "| " + " | ".join(FEATURE_ORDER) + " |",
        "|" + "---|" * len(FEATURE_ORDER),
    ]
    lines += _matrix_rows(np.asarray(res["codebook"]["centroids"], dtype=float))

    lines += [
        "",
        "## Pooled kernel and macrostates",
        "",
        f"Pooled lag-{TAU} kernel P_pool (rows = from-state 0..{K_MICRO - 1}):",
        "",
        "| " + " | ".join(f"to {j}" for j in range(K_MICRO)) + " |",
        "|" + "---|" * K_MICRO,
    ]
    lines += _matrix_rows(res["P_pool"])
    lines += [
        "",
        "Pooled lag-"
        f"{TAU} counts (summed within bots):",
        "",
        "| " + " | ".join(f"to {j}" for j in range(K_MICRO)) + " |",
        "|" + "---|" * K_MICRO,
    ]
    lines += [
        "| " + " | ".join(str(int(v)) for v in row) + " |" for row in res["counts_pool"]
    ]
    lines += [
        "",
        f"- Stationary distribution of P_pool: "
        f"{'/'.join(fmt(float(v)) for v in res['stationary'])}.",
        f"- Macrostate assignment (microstate -> macro): "
        f"{'/'.join(str(int(m)) for m in res['macros'])}.",
        f"- Macrostates (microstates per macro): "
        + "; ".join(
            f"macro {m} = {{{', '.join(str(c) for c in members)}}}"
            for m, members in enumerate(res["macro_cluster_sizes"])
        )
        + ".",
        f"- Macro sizes in frames (pooled): "
        f"{'/'.join(str(int(s)) for s in res['macro_frame_sizes'])} "
        f"(sum {int(sum(res['macro_frame_sizes']))}).",
        "",
    ]

    if gc10 is not None:
        lines += [
            "## Gate G-C fallback detail (tau=10)",
            "",
            f"- CK at tau={TAU_FALLBACK}: {fmt(float(gc10['ck']))} "
            f"(threshold < {G_C_THRESHOLD}); "
            f"{'passes' if float(gc10['ck']) < G_C_THRESHOLD else 'fails'}.",
            f"- P({TAU_FALLBACK})^2 vs P({2 * TAU_FALLBACK}) pooled kernels "
            "were computed once under the pre-declared fallback; no other "
            "tau was tried.",
            "",
        ]

    lines += [
        "## Per-bot record",
        "",
        "| series | cells | frames | error |",
        "|---|---|---|---|",
    ]
    err_by_label = {e["label"]: e["error"] for e in res["errors"]}
    for bot in res["bots"]:
        lines.append(
            f"| {bot['label']} | {bot['n_cells']} | {bot['n_frames']} | |"
        )
    for label, error in err_by_label.items():
        lines.append(f"| {label} | — | — | {error} |")
    lines += [
        "",
        f"Bots entering the pooled fit: {res['n_bots_used']}/{res['n_bots_total']} "
        f"(bot-level errors recorded above, denominator {res['n_bots_total']}). "
        f"Pooled frames: {res['pooled_frames']}.",
        "",
        f"Task 2 outcome: G-A {'PASS' if res['gate_a_pass'] else 'FAIL'} "
        f"(ARI {fmt(ga_ari)} vs >= {G_A_THRESHOLD}); G-C "
        f"{'PASS' if res['gate_c_pass'] else 'FAIL'} "
        f"(tau={TAU} CK {fmt(gc5_ck)}"
        + (
            f"; fallback tau={TAU_FALLBACK} CK {fmt(float(gc10['ck']))}"
            if gc10 is not None
            else ""
        )
        + f" vs < {G_C_THRESHOLD}).",
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    res = run_analysis()
    OUT.write_text(render_markdown(res), encoding="utf-8")
    ga = float(res["gate_a"]["ari"])
    gc = float(res["gate_c_tau5"]["ck"])
    print(
        f"{res['n_bots_used']}/{res['n_bots_total']} bots, "
        f"{res['pooled_frames']} pooled frames -> {OUT}; "
        f"G-A ARI {ga:.4f} ({'PASS' if res['gate_a_pass'] else 'FAIL'}), "
        f"G-C tau={TAU} CK {gc:.4f} "
        f"({'PASS' if res['gate_c_tau5_pass'] else 'FAIL'}"
        + (
            f", fallback tau={TAU_FALLBACK} CK {float(res['gate_c_tau10']['ck']):.4f} "
            f"({'PASS' if res['gate_c_pass'] else 'FAIL'})"
            if res["gate_c_tau10"] is not None
            else ""
        )
        + ")"
    )


if __name__ == "__main__":
    main()
