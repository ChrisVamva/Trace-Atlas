"""Toy FitzHugh-Nagumo synthetic corpus (v5 Arm S fallback / G0 testbed).

Equations and defaults are frozen verbatim from the pre-registered v5 plan
(docs/superpowers/plans/2026-12-21-v5-condition-contrast.md, commit 3f7051c):
12x12 grid, von-Neumann periodic coupling, per-cell I ~ N(0.5, 0.35) and
a ~ N(0.7, 0.15) seeded per recording, dt=0.1, 4000 steps recorded every 4
-> 1000 frames x 144 cells. Control coupling D=0.15 (seeds 1000-1019);
gap-junction-blocked D=0.015 (seeds 2000-2019).

Label (mandatory): toy generator, not BETSE/biology. Results on this corpus
benchmark construction recovery under known ground truth only.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

CONTROL_D = 0.15
BLOCKED_D = 0.015
CONTROL_SEEDS = tuple(range(1000, 1020))
BLOCKED_SEEDS = tuple(range(2000, 2020))

_CONDITION_D = {"control": CONTROL_D, "blocked": BLOCKED_D}
_CONDITION_SEEDS = {"control": CONTROL_SEEDS, "blocked": BLOCKED_SEEDS}


@dataclass(frozen=True)
class Recording:
    """One synthetic recording: traces are cells x frames."""

    traces: np.ndarray
    condition: str
    seed: int


def generate_toy_recording(
    seed: int,
    condition: str,
    *,
    grid: int = 12,
    steps: int = 4000,
    dt: float = 0.1,
    record_every: int = 4,
) -> Recording:
    """Simulate one FHN grid recording under the frozen equations.

    ``grid``/``steps``/``dt``/``record_every`` are keyword-only so tests can
    run cheap small cases; the defaults are the frozen production values.
    """
    if condition not in _CONDITION_D:
        raise ValueError(
            f"condition must be one of {sorted(_CONDITION_D)}, got {condition!r}"
        )
    rng = np.random.default_rng(seed)
    icell = rng.normal(0.5, 0.35, size=(grid, grid))
    acell = rng.normal(0.7, 0.15, size=(grid, grid))
    coupling = _CONDITION_D[condition]
    noise_std = 0.05 * np.sqrt(dt)

    voltage = np.zeros((grid, grid))
    recovery = np.zeros((grid, grid))
    frames = np.empty((steps // record_every, grid * grid))
    out = 0
    for step in range(1, steps + 1):
        neighbour_diff = (
            np.roll(voltage, 1, axis=0)
            + np.roll(voltage, -1, axis=0)
            + np.roll(voltage, 1, axis=1)
            + np.roll(voltage, -1, axis=1)
            - 4.0 * voltage
        )
        dv = (
            voltage
            - voltage**3 / 3.0
            - recovery
            + icell
            + coupling * neighbour_diff
            + rng.normal(0.0, noise_std, size=(grid, grid))
        )
        dw = 0.08 * (voltage + acell - 0.8 * recovery)
        voltage = voltage + dt * dv
        recovery = recovery + dt * dw
        if step % record_every == 0:
            frames[out] = voltage.ravel()
            out += 1
    return Recording(traces=frames.T.copy(), condition=condition, seed=int(seed))


def generate_toy_corpus(
    *,
    grid: int = 12,
    steps: int = 4000,
    dt: float = 0.1,
    record_every: int = 4,
    n_per_condition: int = 20,
) -> list[Recording]:
    """Frozen corpus: control seeds 1000..., then blocked seeds 2000...

    ``n_per_condition`` truncates each frozen seed tuple from its start, so
    labels/seeds mapping is identical at any size prefix of the full corpus.
    """
    corpus: list[Recording] = []
    for condition in ("control", "blocked"):
        for seed in _CONDITION_SEEDS[condition][:n_per_condition]:
            corpus.append(
                generate_toy_recording(
                    seed,
                    condition,
                    grid=grid,
                    steps=steps,
                    dt=dt,
                    record_every=record_every,
                )
            )
    return corpus


def mean_pairwise_corr(recording: Recording) -> float:
    """Mean off-diagonal Pearson correlation of per-cell z-scored traces."""
    traces = np.asarray(recording.traces, dtype=float)
    z = traces - traces.mean(axis=1, keepdims=True)
    norms = np.linalg.norm(z, axis=1, keepdims=True)
    z = np.divide(z, norms, out=np.zeros_like(z), where=norms > 0)
    corr = z @ z.T
    n = corr.shape[0]
    return float((corr.sum() - np.trace(corr)) / (n * (n - 1)))


def condition_contrast(records: list[Recording]) -> float:
    """|mean pairwise corr difference between conditions| (G0 quantity).

    Pooled per condition: mean over that condition's recordings of each
    recording's mean pairwise correlation (per-cell z-scored traces).
    """
    means: dict[str, list[float]] = {}
    for record in records:
        means.setdefault(record.condition, []).append(mean_pairwise_corr(record))
    if len(means) != 2:
        raise ValueError(f"need exactly 2 conditions, got {sorted(means)}")
    (first,), (second,) = ([np.mean(v)] for v in means.values())
    return float(abs(first - second))
