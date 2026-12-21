"""v2 neighbourhoods validation (Task 4, Gate G3).

For each of the 28 raw xenobot recordings in data/raw/calcium_data/
(Varley et al. 2025, CC BY-NC):
  - invariant collective features (Task 2) -> standardise ->
    k-means microstates (Task 3, seed 0)
  - microstate kernels P(tau) and P(2 tau) via microstate_kernel
  - Chapman-Kolmogorov error ||P(tau)^2 - P(2 tau)||_inf at the
    microstate level and coarse-grained to macrostates (spectral
    lumping of P(tau), Task 4)
  - split-half macrostate stability: chronological halves are run
    through the full pipeline (microstates -> kernel at tau ->
    macrostates) separately; each half's frames are then assigned to
    the other half's microstate centroids (standardised-feature
    space, standardisation fit on the full recording so both halves
    share one space) and mapped through the other half's macrostate
    assignment; ARI between the two macrostate labellings of the same
    frames, both directions averaged
  - implied timescales -tau / ln|lambda_i| for the leading
    nontrivial eigenvalues of P(tau), in frames

Gate G3: proceed only if, for a majority of bots (>= 15 of 28),
macro CK error < 0.15 at the chosen tau AND split-half macro
ARI >= 0.6. The verdict and all numbers are written regardless of
outcome; thresholds are fixed here before the run, not tuned to it.

Chosen parameters (fixed a priori from Tasks 1-3 evidence):
  tau = 5 frames. Gate G1 (docs/analysis-lag-sweep.md) produced no
    tau meeting its 2x criterion; tau=5 is the smallest lag in the
    plan diagnostic's peak cross-bot separation window (tau 5-10),
    avoiding the lag-1 autocorrelation dominance v2 exists to fix,
    while 2*tau=10 remains estimable on the shortest (156-frame)
    recording.
  k = 4 microstates (Task 3 headline k), n_macro = 2 macrostates
    (the minimal neighbourhood split: top nontrivial eigenvector).
  Feature mode invariant (Gate G2 decision; seed 0 throughout).

Raw .npz files stay in data/raw/ (gitignored); regenerate with
scripts/fetch_calcium.py first. Run: python scripts/validate_v2.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from trace_atlas.collective import frame_features  # noqa: E402
from trace_atlas.kernel import stationary_distribution  # noqa: E402
from trace_atlas.microstates import (  # noqa: E402
    adjusted_rand_index,
    chapman_kolmogorov_error,
    kmeans_labels,
    macrostates,
    microstate_kernel,
    standardise,
)

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw" / "calcium_data"
OUT = ROOT / "docs" / "analysis-v2-validation.md"

CITATION = (
    "Varley, Pai, Grasso, Lunshof, Levin & Bongard (2025), "
    "Identification of brain-like complex information architectures in "
    "embryonic tissue of Xenopus laevis organoids, Communicative & "
    "Integrative Biology. DOI 10.1080/19420889.2025.2568307 (PMC12520083)."
)

TAU = 5
K_MICRO = 4
N_MACRO = 2
SEED = 0
CK_THRESHOLD = 0.15
ARI_THRESHOLD = 0.6


def feature_matrix(traces: np.ndarray) -> np.ndarray:
    """Standardised invariant collective features, one row per frame."""
    feats = frame_features(traces)
    X = np.column_stack([feats[name] for name in feats])
    return standardise(X)


def lump_kernel(P: np.ndarray, macro: np.ndarray) -> np.ndarray:
    """Coarse-grain kernel P to macrostates, stationary-weighted.

    Q_AB = sum_{i in A} pi_i * sum_{j in B} P_ij / pi_A, with pi the
    stationary distribution of P and pi_A its macrostate mass.
    """
    pi = stationary_distribution(P)
    n_macro = int(macro.max()) + 1
    Q = np.zeros((n_macro, n_macro))
    for a in range(n_macro):
        rows = np.flatnonzero(macro == a)
        mass = pi[rows].sum()
        if mass <= 0:
            raise ValueError(f"macrostate {a} has zero stationary mass")
        for b in range(n_macro):
            cols = np.flatnonzero(macro == b)
            Q[a, b] = float(pi[rows] @ P[np.ix_(rows, cols)].sum(axis=1) / mass)
    return Q


def implied_timescales(P: np.ndarray, tau: int, count: int = 2) -> list[float]:
    """-tau/ln|lambda_i| (frames) for the leading nontrivial eigenvalues."""
    eigvals = np.linalg.eigvals(P)
    order = np.argsort(-np.abs(eigvals), kind="stable")
    trivial = int(np.argmin(np.abs(eigvals - 1.0)))
    times: list[float] = []
    for idx in order:
        if int(idx) == trivial:
            continue
        lam = abs(eigvals[idx])
        if lam <= 0 or lam >= 1:
            times.append(float("inf") if lam >= 1 else float("nan"))
        else:
            times.append(float(-tau / np.log(lam)))
        if len(times) >= count:
            break
    return times


def _half_pipeline(X_half: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Microstate labels, macrostate map, centroids for one half."""
    labels = kmeans_labels(X_half, k=K_MICRO, seed=SEED)
    kernel, _ = microstate_kernel(labels, k=K_MICRO, lag=TAU)
    macro = macrostates(kernel, n_macro=N_MACRO, seed=SEED)
    centroids = np.array(
        [X_half[labels == j].mean(axis=0) for j in range(K_MICRO)]
    )
    return labels, macro, centroids


def _assign_macro(
    X_other: np.ndarray, centroids: np.ndarray, macro: np.ndarray
) -> np.ndarray:
    """Macrostate per frame of X_other via nearest-centroid microstates."""
    dists_sq = ((X_other[:, None, :] - centroids[None, :, :]) ** 2).sum(axis=2)
    micro = np.argmin(dists_sq, axis=1)
    return macro[micro]


def split_half_macro_ari(X: np.ndarray) -> tuple[float, float, float]:
    """Mean of both-direction split-half macrostate ARIs, plus each direction."""
    mid = X.shape[0] // 2
    labels_a, macro_a, cent_a = _half_pipeline(X[:mid])
    labels_b, macro_b, cent_b = _half_pipeline(X[mid:])
    ari_a_to_b = adjusted_rand_index(
        _assign_macro(X[mid:], cent_a, macro_a), macro_b[labels_b]
    )
    ari_b_to_a = adjusted_rand_index(
        _assign_macro(X[:mid], cent_b, macro_b), macro_a[labels_a]
    )
    return float((ari_a_to_b + ari_b_to_a) / 2), ari_a_to_b, ari_b_to_a


def fmt(value: float) -> str:
    if np.isnan(value):
        return "—"
    if np.isinf(value):
        return "inf"
    return f"{value:.4f}"


def main() -> None:
    files = sorted(RAW_DIR.glob("xenobot_series_*.npz"))
    if not files:
        raise SystemExit(f"no raw series under {RAW_DIR}; run fetch_calcium.py")

    rows: list[dict] = []
    for path in files:
        label = path.stem.replace("xenobot_series_", "")
        with np.load(path) as z:
            traces = z[z.files[0]]
        if traces.ndim != 2:
            raise ValueError(f"{path.name}: expected 2D, got {traces.shape}")
        row: dict = {"series": label, "frames": int(traces.shape[1])}
        try:
            X = feature_matrix(traces)
            labels = kmeans_labels(X, k=K_MICRO, seed=SEED)
            P_tau, _ = microstate_kernel(labels, k=K_MICRO, lag=TAU)
            P_2tau, _ = microstate_kernel(labels, k=K_MICRO, lag=2 * TAU)
            macro = macrostates(P_tau, n_macro=N_MACRO, seed=SEED)
            ck_micro = chapman_kolmogorov_error(P_tau, P_2tau, 2)
            ck_macro = chapman_kolmogorov_error(
                lump_kernel(P_tau, macro), lump_kernel(P_2tau, macro), 2
            )
            ari_mean, ari_ab, ari_ba = split_half_macro_ari(X)
            times = implied_timescales(P_tau, TAU, count=2)
            row.update(
                ck_micro=float(ck_micro),
                ck_macro=float(ck_macro),
                ari=float(ari_mean),
                ari_ab=float(ari_ab),
                ari_ba=float(ari_ba),
                t2=float(times[0]) if len(times) > 0 else float("nan"),
                t3=float(times[1]) if len(times) > 1 else float("nan"),
                macro_sizes=np.bincount(macro, minlength=N_MACRO).tolist(),
            )
            row["passes"] = bool(
                row["ck_macro"] < CK_THRESHOLD and row["ari"] >= ARI_THRESHOLD
            )
        except Exception as exc:  # per-bot failure stays visible, counts as fail
            row["error"] = f"{type(exc).__name__}: {exc}"
            row["passes"] = False
        rows.append(row)
        print(f"series {label}: done (pass={row['passes']})")

    n_bots = len(rows)
    majority = n_bots // 2 + 1
    n_pass = sum(r["passes"] for r in rows)
    n_ck = sum(1 for r in rows if r.get("ck_macro", np.inf) < CK_THRESHOLD)
    n_ari = sum(1 for r in rows if r.get("ari", -np.inf) >= ARI_THRESHOLD)
    n_ck_micro = sum(1 for r in rows if r.get("ck_micro", np.inf) < CK_THRESHOLD)
    gate_pass = n_pass >= majority

    def median(key: str) -> float:
        vals = [r[key] for r in rows if key in r and np.isfinite(r[key])]
        return float(np.median(vals)) if vals else float("nan")

    if gate_pass:
        verdict = (
            f"**Gate G3 PASSES**: {n_pass} of {n_bots} bots (majority >= "
            f"{majority}) satisfy both macro CK < {CK_THRESHOLD} and "
            f"split-half macro ARI >= {ARI_THRESHOLD} at tau={TAU}. "
            "Proceed to Tasks 5-6."
        )
    else:
        verdict = (
            f"**Gate G3 FAILS**: only {n_pass} of {n_bots} bots (majority "
            f">= {majority} required) satisfy both macro CK < "
            f"{CK_THRESHOLD} and split-half macro ARI >= {ARI_THRESHOLD} "
            f"at tau={TAU}. Per the plan this is a negative result: stop "
            "here, record it in the README, and do not build the Task 5/6 "
            "v2 datasets or UI. These numbers are reported as computed; "
            "no thresholds were tuned to pass."
        )

    lines = [
        "# v2 neighbourhoods validation (Task 4, Gate G3)",
        "",
        f"Source: {CITATION} Raw series in gitignored `data/raw/`; "
        "this doc holds only derived aggregates. CC BY-NC.",
        "",
        "## Method",
        "",
        f"- Features: invariant collective features (`frame_features`, "
        f"Task 2 definition order), standardised per bot over the full "
        f"recording; k-means microstates k={K_MICRO}, seed={SEED} "
        f"(Task 3). Feature mode: invariant (Gate G2 decision).",
        f"- Kernels: `microstate_kernel` at tau={TAU} and 2*tau="
        f"{2 * TAU} frames. Macrostates: spectral lumping of P(tau) "
        f"into n_macro={N_MACRO} (top nontrivial right eigenvector, "
        f"seeded k-means in the embedding).",
        "- CK error: ||P(tau)^2 - P(2tau)||_inf (max absolute row sum). "
        "Reported at microstate level and coarse-grained to the "
        "macrostate lumping of P(tau), each kernel lumped with its "
        "own stationary distribution; the gate "
        "uses the macro (coarse-grained) version per the Task 4 "
        "interface, with the micro value shown for transparency.",
        "- Split-half macro ARI: chronological halves through the full "
        "pipeline separately; each half's frames assigned via the other "
        "half's microstate centroids and macrostate map; ARI (direct "
        "combinatorial implementation) between the two macrostate "
        "labellings of the same frames, both directions averaged.",
        "- Implied timescales: -tau/ln|lambda_i| in frames for the two "
        "leading nontrivial eigenvalues of P(tau) (t2, t3).",
        "- Chosen tau rationale: Gate G1 met its 2x criterion at no lag "
        "(docs/analysis-lag-sweep.md); tau=5 is the smallest lag in the "
        "plan diagnostic's peak cross-bot window (5-10), avoiding lag-1 "
        "autocorrelation dominance while 2*tau stays estimable on the "
        "shortest recording. Parameters were fixed before this run "
        "from Tasks 1-3 evidence, not tuned on these results.",
        "",
        "## Gate G3 verdict",
        "",
        verdict,
        "",
        f"- Bots satisfying both criteria (macro CK < {CK_THRESHOLD} "
        f"AND ARI >= {ARI_THRESHOLD}): {n_pass}/{n_bots} "
        f"(majority >= {majority}).",
        f"- Bots with macro CK < {CK_THRESHOLD}: {n_ck}/{n_bots}; "
        f"micro CK < {CK_THRESHOLD}: {n_ck_micro}/{n_bots}; "
        f"ARI >= {ARI_THRESHOLD}: {n_ari}/{n_bots}.",
        f"- Medians over bots: macro CK {fmt(median('ck_macro'))}, "
        f"micro CK {fmt(median('ck_micro'))}, split-half macro ARI "
        f"{fmt(median('ari'))}.",
        "",
        "## Per-bot results",
        "",
        "| series | frames | CK micro | CK macro | split-half ARI "
        "(mean; A->B/B->A) | t2 | t3 | macro sizes | both pass |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        if "error" in r:
            lines.append(
                f"| {r['series']} | {r['frames']} | — | — | — | — | — | — "
                f"| no ({r['error']}) |"
            )
        else:
            lines.append(
                f"| {r['series']} | {r['frames']} | {fmt(r['ck_micro'])} "
                f"| {fmt(r['ck_macro'])} | {fmt(r['ari'])} "
                f"({fmt(r['ari_ab'])}/{fmt(r['ari_ba'])}) | {fmt(r['t2'])} "
                f"| {fmt(r['t3'])} | {'/'.join(map(str, r['macro_sizes']))} "
                f"| {'yes' if r['passes'] else 'no'} |"
            )
    lines += [
        "",
        f"Gate G3 rule: majority (>= {majority} of {n_bots}) of bots with "
        f"macro CK < {CK_THRESHOLD} at tau={TAU} AND split-half macro "
        f"ARI >= {ARI_THRESHOLD}. Outcome: {'PASS' if gate_pass else 'FAIL'} "
        f"({n_pass}/{n_bots} bots satisfy both).",
        "",
    ]

    OUT.write_text("\n".join(lines), encoding="utf-8")
    print(f"{n_bots} bots -> {OUT}; G3 {'PASS' if gate_pass else 'FAIL'}")


if __name__ == "__main__":
    main()
