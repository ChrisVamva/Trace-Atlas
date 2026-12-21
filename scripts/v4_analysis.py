"""v4 pooled HMM temporal states: pooled fit + Gates G-A and G-C (Task 2).

Frozen configuration (pre-registered v4 plan, Task 0, commit 2521077):
unsmoothed five invariant features, pooled standardisation, GaussianHMM
n_components=4, diag covariance, seed 0, n_iter=200, tol=1e-4,
init_params="stmc", min_covar=1e-3 (see ``trace_atlas.hmm_states``).
Per-bot Viterbi decoding; pooled lag-1 kernel. Gate G-A (>= 0.80):
model B trained on pooled temporal half-1 sequences vs full model A on
half-2 frames (each with its own pooled standardisation), ARI. Gate G-C
(< 0.15): pooled CK error ||P(1)^2 - P(2)||_inf; if it fails, ONE declared
tau=2 fallback ||P(2)^2 - P(4)||_inf is evaluated once. No other tau,
no tuning. A pooled state that is never Viterbi-decoded (zero kernel
row) is a gate-relevant failure recorded here: denominator stays 28,
no k reduction, no crash-swallowing.

Importable helpers (``load_bot_features``, ``fit_full_hmm``,
``decode_all_bots``, ``pooled_counts``, ``pooled_kernel``,
``temporal_half_sequences``, ``gate_a``, ``gate_c``, ``run_analysis``,
``render_markdown``) are reused by Task 3 (fingerprints + Gate G-B).
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from trace_atlas.calcium import kernel_from_counts  # noqa: E402
from trace_atlas.collective import frame_features  # noqa: E402
from trace_atlas.hmm_states import HMM_CONFIG, decode_hmm, train_hmm  # noqa: E402
from trace_atlas.kernel import stationary_distribution  # noqa: E402
from trace_atlas.microstates import (  # noqa: E402
    adjusted_rand_index,
    chapman_kolmogorov_error,
)

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw" / "calcium_data"
OUT = ROOT / "docs" / "analysis-v4.md"

CITATION = (
    "Varley, Pai, Grasso, Lunshof, Levin & Bongard (2025), "
    "Identification of brain-like complex information architectures in "
    "embryonic tissue of Xenopus laevis organoids, Communicative & "
    "Integrative Biology. DOI 10.1080/19420889.2025.2568307 (PMC12520083)."
)

N_STATES = HMM_CONFIG["n_components"]  # 4, frozen
TAU = 1
TAU_FALLBACK = 2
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
    """Unsmoothed per-frame features for every bot under ``raw_dir``.

    Returns ``(bots, errors)``. Each bot is a dict with ``label``,
    ``n_cells``, ``n_frames`` and ``X`` (n_frames x 5, unstandardised
    unsmoothed features in FEATURE_ORDER). A bot whose file fails to load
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
            feats = frame_features(traces)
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


def monitor_info(model) -> dict:
    """EM convergence record from hmmlearn's ``monitor_`` (never hidden)."""
    monitor = getattr(model, "monitor_", None)
    history = list(getattr(monitor, "history", [])) if monitor is not None else []
    return {
        "converged": bool(getattr(monitor, "converged", False)),
        # hmmlearn>=0.3 ConvergenceMonitor exposes `iter` (0-based count
        # of EM iterations run); fall back to history length.
        "n_iter_run": int(
            getattr(monitor, "iter", getattr(monitor, "n_iter_run", len(history)))
        ),
        "history": [float(v) for v in history],
        "final_loglik": float(history[-1]) if history else float("nan"),
        "initial_loglik": float(history[0]) if history else float("nan"),
    }


def fit_full_hmm(bots: list[dict]):
    """Frozen pooled HMM fit A on all bots' full unsmoothed sequences."""
    return train_hmm([bot["X"] for bot in bots])


def decode_all_bots(
    bots: list[dict], model, mean: np.ndarray, sd: np.ndarray
) -> list[np.ndarray]:
    """Per-bot Viterbi label sequence under the given model, in bot order."""
    return [decode_hmm(model, mean, sd, bot["X"]) for bot in bots]


def pooled_counts(
    labels_by_bot: list[np.ndarray], k: int, lag: int
) -> np.ndarray:
    """Lag-``lag`` transition counts summed within bots (never across).

    Same counting as ``microstate_kernel`` applied per bot and summed;
    computed directly so a bot that never visits a state contributes
    zero counts instead of aborting the pooled fit.
    """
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
    """Row-normalised pooled kernel and its counts at ``lag``.

    A state with no outgoing pooled pairs (e.g. never Viterbi-decoded)
    keeps an all-zero row: that is a gate-relevant failure surfaced by
    ``run_analysis``/``gate_c``, not an exception here and not a silent
    k reduction.
    """
    counts = pooled_counts(labels_by_bot, k, lag)
    totals = counts.sum(axis=1)
    kernel = np.zeros((k, k), dtype=float)
    nonempty = totals > 0
    kernel[nonempty] = counts[nonempty] / totals[nonempty, None]
    return kernel, counts


def temporal_half_sequences(
    bots: list[dict],
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Per-bot (half-1, half-2) raw feature sequences (floor split)."""
    half1 = [bot["X"][: bot["X"].shape[0] // 2] for bot in bots]
    half2 = [bot["X"][bot["X"].shape[0] // 2 :] for bot in bots]
    return half1, half2


def degenerate_states(counts: np.ndarray) -> list[int]:
    """States with no outgoing pooled pairs (zero counts row)."""
    return np.flatnonzero(counts.sum(axis=1) == 0).astype(int).tolist()


def gate_a(bots: list[dict], model_a, mean_a, sd_a, k: int = N_STATES) -> dict:
    """Gate G-A: half-1 model B vs full model A on half-2 frames.

    Model B is trained via ``train_hmm`` on the pooled temporal half-1
    sequences (its own pooled standardisation inside). Each bot's
    half-2 frames are Viterbi-decoded with A and with B; ARI is over
    all pooled half-2 frames (bots concatenated in bot order).
    """
    half1_seqs, half2_seqs = temporal_half_sequences(bots)
    model_b, mean_b, sd_b = train_hmm(half1_seqs)
    labels_a = np.concatenate(
        [decode_hmm(model_a, mean_a, sd_a, X) for X in half2_seqs]
    )
    labels_b = np.concatenate(
        [decode_hmm(model_b, mean_b, sd_b, X) for X in half2_seqs]
    )
    return {
        "ari": adjusted_rand_index(labels_a, labels_b),
        "n_half1": int(sum(X.shape[0] for X in half1_seqs)),
        "n_half2": int(sum(X.shape[0] for X in half2_seqs)),
        "model_b": model_b,
        "mean_b": mean_b,
        "sd_b": sd_b,
        "monitor_b": monitor_info(model_b),
        "labels_a_half2": labels_a,
        "labels_b_half2": labels_b,
        "occupancy_a_half2": np.bincount(labels_a, minlength=k),
        "occupancy_b_half2": np.bincount(labels_b, minlength=k),
    }


def gate_c(
    labels_by_bot: list[np.ndarray], tau: int, k: int = N_STATES
) -> dict:
    """Pooled CK error ||P(tau)^2 - P(2 tau)||_inf at ``tau``.

    If either pooled kernel has a zero row (degenerate state), CK is
    undefined (``chapman_kolmogorov_error`` validates rows sum to 1):
    ``ck`` is NaN, the degenerate states are listed, and the gate fails
    -- recorded, never crashed away or silently dropped.
    """
    P_tau, counts_tau = pooled_kernel(labels_by_bot, k, lag=tau)
    P_2tau, counts_2tau = pooled_kernel(labels_by_bot, k, lag=2 * tau)
    bad = sorted(set(degenerate_states(counts_tau)) | set(degenerate_states(counts_2tau)))
    if bad:
        ck = float("nan")
    else:
        ck = chapman_kolmogorov_error(P_tau, P_2tau, 2)
    return {
        "tau": int(tau),
        "ck": ck,
        "degenerate_states": bad,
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
    model, mean, sd = fit_full_hmm(bots)
    monitor = monitor_info(model)
    labels_by_bot = decode_all_bots(bots, model, mean, sd)
    pooled_labels = np.concatenate(labels_by_bot)
    occupancy = np.bincount(pooled_labels, minlength=N_STATES)

    P_pool, counts_pool = pooled_kernel(labels_by_bot, N_STATES, lag=1)
    degenerate = degenerate_states(counts_pool)
    if degenerate:
        stationary = np.full(N_STATES, np.nan)
    else:
        stationary = stationary_distribution(P_pool)

    ga = gate_a(bots, model, mean, sd)
    ga_pass = bool(ga["ari"] >= G_A_THRESHOLD)
    # A never-decoded state under A or B is gate-relevant: fail G-A too
    # is NOT declared here (ARI is still computable); it is recorded in
    # occupancy/verdict text. Only G-C is undefined by a zero row.
    gc1 = gate_c(labels_by_bot, tau=TAU)
    gc1_pass = bool(np.isfinite(gc1["ck"]) and gc1["ck"] < G_C_THRESHOLD)

    gc2 = None
    gc_pass_tau = None
    if gc1_pass:
        gc_pass_tau = TAU
    else:
        # Single pre-declared fallback, evaluated once.
        gc2 = gate_c(labels_by_bot, tau=TAU_FALLBACK)
        if np.isfinite(gc2["ck"]) and gc2["ck"] < G_C_THRESHOLD:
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
        "model": model,
        "mean": mean,
        "sd": sd,
        "monitor": monitor,
        "monitor_b": ga["monitor_b"],
        "labels_by_bot": labels_by_bot,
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


def fmt(value: float) -> str:
    if np.isnan(value):
        return "—"
    return f"{value:.4f}"


def _matrix_rows(M: np.ndarray) -> list[str]:
    return ["| " + " | ".join(fmt(float(v)) for v in row) + " |" for row in M]


def _counts_rows(M: np.ndarray) -> list[str]:
    return ["| " + " | ".join(str(int(v)) for v in row) + " |" for row in M]


def _monitor_lines(title: str, monitor: dict, n_frames: int) -> list[str]:
    hist = monitor["history"]
    lines = [
        f"### {title}",
        "",
        f"- converged (tol={HMM_CONFIG['tol']}): {monitor['converged']}",
        f"- iterations run: {monitor['n_iter_run']} "
        f"(frozen n_iter={HMM_CONFIG['n_iter']})",
        f"- log-likelihood: first {fmt(monitor['initial_loglik'])}, "
        f"final {fmt(monitor['final_loglik'])} "
        f"(over {n_frames} frames; "
        f"final/frame {fmt(monitor['final_loglik'] / n_frames)}).",
        f"- EM history entries recorded: {len(hist)}; "
        f"monotone non-decreasing: "
        f"{all(b >= a - 1e-9 for a, b in zip(hist, hist[1:]))}.",
        "",
    ]
    return lines


def render_markdown(res: dict) -> str:
    ga_ari = float(res["gate_a"]["ari"])
    gc1_ck = float(res["gate_c_tau1"]["ck"])
    gc2 = res["gate_c_tau2"]
    both_pass = res["gate_a_pass"] and res["gate_c_pass"]
    degener = res["degenerate_states"]

    if res["gate_a_pass"]:
        ga_verdict = f"ARI {fmt(ga_ari)} >= {G_A_THRESHOLD} — **G-A PASSES**."
    else:
        ga_verdict = f"ARI {fmt(ga_ari)} < {G_A_THRESHOLD} — **G-A FAILS**."

    def ck_text(gc: dict) -> str:
        if np.isfinite(gc["ck"]):
            return fmt(float(gc["ck"]))
        return (
            "undefined (zero pooled kernel row for state(s) "
            + ", ".join(str(s) for s in gc["degenerate_states"])
            + "; CK requires row-stochastic kernels)"
        )

    if res["gate_c_tau1_pass"]:
        gc_verdict = (
            f"CK at tau={TAU} is {fmt(gc1_ck)} < {G_C_THRESHOLD} — "
            f"**G-C PASSES** at the primary tau={TAU} (no fallback evaluated)."
        )
    elif gc2 is not None and res["gate_c_pass"]:
        gc_verdict = (
            f"CK at tau={TAU} is {ck_text(res['gate_c_tau1'])} "
            f"(fails, threshold < {G_C_THRESHOLD}); the single "
            f"pre-declared fallback tau={TAU_FALLBACK} gives CK "
            f"{fmt(float(gc2['ck']))} < {G_C_THRESHOLD} — "
            f"**G-C PASSES** via the tau={TAU_FALLBACK} fallback."
        )
    else:
        gc2_line = (
            f"CK at fallback tau={TAU_FALLBACK} is {ck_text(gc2)} "
            f"(threshold < {G_C_THRESHOLD}) — **G-C FAILS** at both "
            f"tau={TAU} and the tau={TAU_FALLBACK} fallback."
            if gc2 is not None
            else "no fallback result recorded — **G-C FAILS**."
        )
        gc_verdict = (
            f"CK at tau={TAU} is {ck_text(res['gate_c_tau1'])} "
            f"(threshold < {G_C_THRESHOLD}); {gc2_line}"
        )

    degener_line = (
        f"**Degenerate state(s) (gate-relevant failure): "
        f"{', '.join(str(s) for s in degener)}** — pooled lag-1 counts row "
        "is all zero (state never Viterbi-decoded with an outgoing pair); "
        f"denominator stays {res['n_bots_total']}, no k reduction. "
        "G-C is undefined at those taus and fails."
        if degener
        else "No degenerate pooled state: every state is Viterbi-decoded "
        "with outgoing lag-1 pairs."
    )

    if both_pass and not degener:
        task_next = (
            "Both Task 2 gates pass; proceed to Task 3 (fingerprints + "
            "Gate G-B). Task 4 remains conditional on G-B."
        )
    else:
        task_next = (
            "At least one Task 2 gate fails (or a degenerate state was "
            "recorded); per the plan Task 3+ are cancelled and Task 5 "
            "documents the negative result. This record stands as "
            "computed; no parameters were tuned to pass."
        )

    cfg = ", ".join(f"{k}={v}" for k, v in HMM_CONFIG.items())
    lines = [
        "# v4 HMM temporal states (Task 2: pooled fit + Gates G-A and G-C)",
        "",
        f"Source: {CITATION} Raw series in gitignored `data/raw/`; "
        "this doc holds only derived aggregates. CC BY-NC.",
        "",
        "## Method (pre-registered, frozen at Task 0 commit 2521077)",
        "",
        f"- Features: the five invariant collective features "
        f"({', '.join(FEATURE_ORDER)}), **unsmoothed** per bot.",
        f"- Model A: GaussianHMM({cfg}) trained by EM on all bots pooled "
        f"as independent sequences (pooled standardisation inside "
        f"`train_hmm`, stored with the model). Bots used: "
        f"{res['n_bots_used']}/{res['n_bots_total']}; pooled frames: "
        f"{res['pooled_frames']}.",
        "- Decoding: Viterbi (`predict`) per bot. No macrostates.",
        f"- Pooled kernel: lag-1 Viterbi transition counts counted within "
        f"each bot only and summed over bots (no cross-bot transitions), "
        f"row-normalised.",
        f"- Gate G-A (>= {G_A_THRESHOLD}): model B trained via "
        f"`train_hmm` on pooled temporal half-1 sequences (own pooled "
        f"standardisation); each bot's half-2 frames decoded with A and "
        f"with B; ARI over all pooled half-2 frames "
        f"(half-1 n={res['gate_a']['n_half1']}, "
        f"half-2 n={res['gate_a']['n_half2']}).",
        f"- Gate G-C (< {G_C_THRESHOLD}): pooled CK error "
        f"||P(1)^2 - P(2)||_inf on Viterbi sequences; the single "
        f"pre-declared fallback tau={TAU_FALLBACK} "
        f"(||P(2)^2 - P(4)||_inf) is evaluated once, only if tau=1 fails.",
        "- Leakage disclosure: pooled standardisation/training of model "
        "A includes all frames (including halves later used for Task 3 "
        "fingerprints); G-A's refit protocol bounds it. Features are "
        "unsmoothed, so no frame averages across the half boundary.",
        "",
        "## Gate verdicts (Task 2)",
        "",
        f"- **Gate G-A:** {ga_verdict} (ARI = {fmt(ga_ari)}; threshold "
        f">= {G_A_THRESHOLD}; half-1 n={res['gate_a']['n_half1']}, "
        f"half-2 n={res['gate_a']['n_half2']}).",
        f"- **Gate G-C:** {gc_verdict} (tau=1 CK = {ck_text(res['gate_c_tau1'])}; "
        f"threshold < {G_C_THRESHOLD}).",
        f"- {degener_line}",
        f"- Next step: {task_next}",
        "",
        "## Pooled fit diagnostics",
        "",
    ]
    lines += _monitor_lines(
        "Model A (full pooled fit) EM convergence", res["monitor"], res["pooled_frames"]
    )
    lines += _monitor_lines(
        "Model B (half-1 refit, G-A) EM convergence",
        res["monitor_b"],
        int(res["gate_a"]["n_half1"]),
    )
    lines += [
        f"- State occupancy (pooled Viterbi frames, states "
        f"0..{N_STATES - 1}): "
        f"{'/'.join(str(int(s)) for s in res['occupancy'])} "
        f"(sum {int(res['occupancy'].sum())}); fractions "
        f"{'/'.join(fmt(float(v)) for v in res['occupancy'] / res['pooled_frames'])}.",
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
        lines.append(f"| {name} | {fmt(float(mean))} | {fmt(float(sd))} |")
    lines += [
        "",
        "- Model A emission means (standardised space, rows = states "
        f"0..{N_STATES - 1}):",
        "",
        "| " + " | ".join(FEATURE_ORDER) + " |",
        "|" + "---|" * len(FEATURE_ORDER),
    ]
    lines += _matrix_rows(np.asarray(res["model"].means_, dtype=float))
    lines += [
        "",
        "- Model A learned transition matrix (rows = from-state):",
        "",
        "| " + " | ".join(f"to {j}" for j in range(N_STATES)) + " |",
        "|" + "---|" * N_STATES,
    ]
    lines += _matrix_rows(np.asarray(res["model"].transmat_, dtype=float))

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
    lines += _matrix_rows(res["P_pool"])
    lines += [
        "",
        "Pooled lag-1 counts (summed within bots):",
        "",
        "| " + " | ".join(f"to {j}" for j in range(N_STATES)) + " |",
        "|" + "---|" * N_STATES,
    ]
    lines += _counts_rows(res["counts_pool"])
    lines += [
        "",
        f"- Stationary distribution of P(1): "
        f"{'/'.join(fmt(float(v)) for v in res['stationary'])}.",
        "",
        "## Gate G-C detail",
        "",
        f"- tau=1: CK = {ck_text(res['gate_c_tau1'])} "
        f"(threshold < {G_C_THRESHOLD}); "
        f"P(1)^2 vs directly estimated P(2).",
    ]
    if gc2 is not None:
        lines += [
            f"- tau=2 fallback (evaluated once, "
            f"{'passes' if float(gc2['ck']) < G_C_THRESHOLD else 'fails'}): "
            f"CK = {ck_text(gc2)} (threshold < {G_C_THRESHOLD}); "
            f"P(2)^2 vs directly estimated P(4). No other tau was tried.",
            "",
            "P(2) (pooled lag-2 empirical kernel):",
            "",
            "| " + " | ".join(f"to {j}" for j in range(N_STATES)) + " |",
            "|" + "---|" * N_STATES,
        ]
        lines += _matrix_rows(gc2["P_tau"])
        lines += [
            "",
            "P(4) (pooled lag-4 empirical kernel):",
            "",
            "| " + " | ".join(f"to {j}" for j in range(N_STATES)) + " |",
            "|" + "---|" * N_STATES,
        ]
        lines += _matrix_rows(gc2["P_2tau"])
    lines += [
        "",
        "## Per-bot record",
        "",
        "| series | cells | frames | error |",
        "|---|---|---|---|",
    ]
    err_by_label = {e["label"]: e["error"] for e in res["errors"]}
    label_by_bot = {b["label"]: b for b in res["bots"]}
    for label in EXPECTED_LABELS:
        if label in err_by_label:
            lines.append(f"| {label} | — | — | {err_by_label[label]} |")
        else:
            b = label_by_bot[label]
            lines.append(f"| {label} | {b['n_cells']} | {b['n_frames']} | |")
    lines += [
        "",
        f"Bots entering the pooled fit: {res['n_bots_used']}/{res['n_bots_total']} "
        f"(bot-level errors recorded above, denominator {res['n_bots_total']}). "
        f"Pooled frames: {res['pooled_frames']}.",
        "",
        f"Task 2 outcome: G-A {'PASS' if res['gate_a_pass'] else 'FAIL'} "
        f"(ARI {fmt(ga_ari)} vs >= {G_A_THRESHOLD}); G-C "
        f"{'PASS' if res['gate_c_pass'] else 'FAIL'} "
        f"(tau=1 CK {ck_text(res['gate_c_tau1'])}"
        + (
            f"; fallback tau=2 CK {ck_text(gc2)}"
            if gc2 is not None
            else ""
        )
        + f" vs < {G_C_THRESHOLD}); degenerate states: "
        + (", ".join(str(s) for s in degener) if degener else "none")
        + ".",
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    res = run_analysis()
    OUT.write_text(render_markdown(res), encoding="utf-8")
    ga = float(res["gate_a"]["ari"])
    gc = float(res["gate_c_tau1"]["ck"])
    print(
        f"{res['n_bots_used']}/{res['n_bots_total']} bots, "
        f"{res['pooled_frames']} pooled frames -> {OUT}; "
        f"G-A ARI {ga:.4f} ({'PASS' if res['gate_a_pass'] else 'FAIL'}), "
        f"G-C tau={TAU} CK {fmt(gc)} "
        f"({'PASS' if res['gate_c_tau1_pass'] else 'FAIL'}"
        + (
            f", fallback tau={TAU_FALLBACK} CK {fmt(float(res['gate_c_tau2']['ck']))} "
            f"({'PASS' if res['gate_c_pass'] else 'FAIL'})"
            if res["gate_c_tau2"] is not None
            else ""
        )
        + f"); degenerate states {res['degenerate_states']}; "
        f"model A converged={res['monitor']['converged']} "
        f"iters={res['monitor']['n_iter_run']}"
    )


if __name__ == "__main__":
    main()
