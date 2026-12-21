# v3 shared codebook (Task 2: pooled codebook + Gates G-A and G-C)

Source: Varley, Pai, Grasso, Lunshof, Levin & Bongard (2025), Identification of brain-like complex information architectures in embryonic tissue of Xenopus laevis organoids, Communicative & Integrative Biology. DOI 10.1080/19420889.2025.2568307 (PMC12520083). Raw series in gitignored `data/raw/`; this doc holds only derived aggregates. CC BY-NC.

## Method (pre-registered, frozen at BASE b935717)

- Features: the five invariant collective features (mean_signal, active_fraction, rss, participation_ratio, std_signal), centred-smoothed per bot on the full recording (window=5, edge-shrunk).
- Shared codebook A: pooled standardisation over all smoothed frames, k-means k=6, seed=0, n_init=8. Bots used: 28/28; pooled frames: 7614.
- Pooled kernel: lag-5 transitions counted within each bot only and summed over bots (no cross-bot transitions), row-normalised. Macrostates: `macrostates(P_pool, 3)`, seed=0, from the pooled lag-5 kernel.
- Gate G-A (>= 0.8): per-bot temporal halves of the smoothed series; pooled half-1 frames -> codebook B (own pooled standardisation inside `fit_codebook`); pooled half-2 frames assigned by A and by B; ARI between the two labellings (half-1 n=3802, half-2 n=3812).
- Gate G-C (< 0.15): pooled microstate CK error ||P(tau)^2 - P(2tau)||_inf at tau=5; the single pre-declared fallback tau=10 is evaluated once, only if tau=5 fails.
- Leakage disclosure: standardisation and codebook A are fit on all frames (including halves used later for G-B fingerprints); G-A bounds this by refitting on half-1 only. Centred smoothing on the full recording means frames at the half boundary average across it (disclosed, not hidden).

## Gate verdicts (Task 2)

- **Gate G-A:** ARI 0.4458 < 0.8 — **G-A FAILS**. (ARI = 0.4458; threshold >= 0.8; half-1 n=3802, half-2 n=3812).
- **Gate G-C:** CK at tau=5 is 0.2637 >= 0.15; CK at fallback tau=10 is 0.3636 >= 0.15 — **G-C FAILS** at both tau=5 and the tau=10 fallback. (tau=5 CK = 0.2637; threshold < 0.15).
- Next step: At least one Task 2 gate fails; per the plan Task 3+ are cancelled and Task 5 documents the negative result. This record stands as computed; no parameters were tuned to pass.

## Pooled codebook

- Pooled frames: 7614 from 28/28 bots.
- Cluster sizes (microstates 0..5): 881/775/1883/2193/430/1452.
- Pooled mean/std (codebook standardisation):

| feature | pooled mean | pooled sd |
|---|---|---|
| mean_signal | 0.0000 | 0.0906 |
| active_fraction | 0.1324 | 0.0392 |
| rss | 11.6058 | 3.3582 |
| participation_ratio | 0.2069 | 0.0885 |
| std_signal | 0.9807 | 0.1489 |

- Centroids (standardised space, rows = microstates 0..5):

| mean_signal | active_fraction | rss | participation_ratio | std_signal |
|---|---|---|---|---|
| -0.1817 | -1.1180 | -1.2931 | 0.2694 | -1.3652 |
| -1.6244 | -0.2969 | 0.8735 | -0.1521 | 0.9207 |
| 0.3857 | 0.2968 | 0.8261 | -0.4826 | 0.4700 |
| 0.0180 | -0.5783 | -0.0645 | -0.6706 | -0.4567 |
| 1.4313 | 2.5440 | 0.1995 | 1.2569 | 1.5979 |
| 0.0260 | 0.5719 | -0.7146 | 1.1842 | -0.0559 |

## Pooled kernel and macrostates

Pooled lag-5 kernel P_pool (rows = from-state 0..5):

| to 0 | to 1 | to 2 | to 3 | to 4 | to 5 |
|---|---|---|---|---|---|
| 0.5165 | 0.0433 | 0.0057 | 0.2828 | 0.0091 | 0.1425 |
| 0.0423 | 0.4822 | 0.1480 | 0.2140 | 0.0013 | 0.1123 |
| 0.0038 | 0.0651 | 0.6285 | 0.2104 | 0.0195 | 0.0727 |
| 0.1207 | 0.0680 | 0.1761 | 0.5645 | 0.0042 | 0.0666 |
| 0.0073 | 0.0122 | 0.0900 | 0.0195 | 0.6375 | 0.2336 |
| 0.0823 | 0.0541 | 0.1020 | 0.1069 | 0.0570 | 0.5977 |

Pooled lag-5 counts (summed within bots):

| to 0 | to 1 | to 2 | to 3 | to 4 | to 5 |
|---|---|---|---|---|---|
| 453 | 38 | 5 | 248 | 8 | 125 |
| 32 | 365 | 112 | 162 | 1 | 85 |
| 7 | 120 | 1159 | 388 | 36 | 134 |
| 261 | 147 | 381 | 1221 | 9 | 144 |
| 3 | 5 | 37 | 8 | 262 | 96 |
| 117 | 77 | 145 | 152 | 81 | 850 |

- Stationary distribution of P_pool: 0.1175/0.1006/0.2460/0.2939/0.0501/0.1919.
- Macrostate assignment (microstate -> macro): 1/0/0/0/2/0.
- Macrostates (microstates per macro): macro 0 = {1, 2, 3, 5}; macro 1 = {0}; macro 2 = {4}.
- Macro sizes in frames (pooled): 6303/881/430 (sum 7614).

## Gate G-C fallback detail (tau=10)

- CK at tau=10: 0.3636 (threshold < 0.15); fails.
- P(10)^2 vs P(20) pooled kernels were computed once under the pre-declared fallback; no other tau was tried.

## Per-bot record

| series | cells | frames | error |
|---|---|---|---|
| 01 | 173 | 288 | |
| 02 | 167 | 288 | |
| 03 | 156 | 237 | |
| 04 | 195 | 267 | |
| 05 | 210 | 288 | |
| 06 | 128 | 225 | |
| 07 | 223 | 270 | |
| 08 | 119 | 288 | |
| 09 | 283 | 273 | |
| 10 | 28 | 288 | |
| 11 | 293 | 273 | |
| 12 | 91 | 273 | |
| 13 | 205 | 261 | |
| 14 | 121 | 276 | |
| 16 | 183 | 288 | |
| 17 | 113 | 288 | |
| 18 | 51 | 243 | |
| 19 | 170 | 261 | |
| 20 | 154 | 156 | |
| 21 | 57 | 279 | |
| 22 | 116 | 288 | |
| 24 | 219 | 288 | |
| 26 | 67 | 288 | |
| 27 | 155 | 288 | |
| 29 | 61 | 288 | |
| 30 | 81 | 288 | |
| 31 | 171 | 288 | |
| 32 | 130 | 288 | |

Bots entering the pooled fit: 28/28 (bot-level errors recorded above, denominator 28). Pooled frames: 7614.

Task 2 outcome: G-A FAIL (ARI 0.4458 vs >= 0.8); G-C FAIL (tau=5 CK 0.2637; fallback tau=10 CK 0.3636 vs < 0.15).
