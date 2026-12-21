"""Trace Atlas core mathematics."""

from trace_atlas.calcium import (
    band_indices,
    exemplar_cell,
    kernel_distance,
    kernel_from_counts,
    occupancy,
    pooled_sampled_counts,
    tertile_thresholds,
    transition_counts,
)
from trace_atlas.kernel import (
    sampled_trace,
    schur_trace,
    stationary_distribution,
    validate_kernel,
)
from trace_atlas.synthetic import (
    Recording,
    condition_contrast,
    generate_toy_corpus,
    generate_toy_recording,
    mean_pairwise_corr,
)

__all__ = [
    "Recording",
    "band_indices",
    "condition_contrast",
    "exemplar_cell",
    "generate_toy_corpus",
    "generate_toy_recording",
    "kernel_distance",
    "kernel_from_counts",
    "mean_pairwise_corr",
    "occupancy",
    "pooled_sampled_counts",
    "sampled_trace",
    "schur_trace",
    "stationary_distribution",
    "tertile_thresholds",
    "transition_counts",
    "validate_kernel",
]
