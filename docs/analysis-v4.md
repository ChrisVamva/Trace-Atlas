# v4 HMM temporal states (Task 2: pooled fit + Gates G-A and G-C)

Source: Varley, Pai, Grasso, Lunshof, Levin & Bongard (2025), Identification of brain-like complex information architectures in embryonic tissue of Xenopus laevis organoids, Communicative & Integrative Biology. DOI 10.1080/19420889.2025.2568307 (PMC12520083). Raw series in gitignored `data/raw/`; this doc holds only derived aggregates. CC BY-NC.

## Method (pre-registered, frozen at Task 0 commit 2521077)

- Features: the five invariant collective features (mean_signal, active_fraction, rss, participation_ratio, std_signal), **unsmoothed** per bot.
- Model A: GaussianHMM(n_components=4, covariance_type=diag, n_iter=200, tol=0.0001, random_state=0, init_params=stmc, min_covar=0.001) trained by EM on all bots pooled as independent sequences (pooled standardisation inside `train_hmm`, stored with the model). Bots used: 28/28; pooled frames: 7614.
- Decoding: Viterbi (`predict`) per bot. No macrostates.
- Pooled kernel: lag-1 Viterbi transition counts counted within each bot only and summed over bots (no cross-bot transitions), row-normalised.
- Gate G-A (>= 0.8): model B trained via `train_hmm` on pooled temporal half-1 sequences (own pooled standardisation); each bot's half-2 frames decoded with A and with B; ARI over all pooled half-2 frames (half-1 n=3802, half-2 n=3812).
- Gate G-C (< 0.15): pooled CK error ||P(1)^2 - P(2)||_inf on Viterbi sequences; the single pre-declared fallback tau=2 (||P(2)^2 - P(4)||_inf) is evaluated once, only if tau=1 fails.
- Leakage disclosure: pooled standardisation/training of model A includes all frames (including halves later used for Task 3 fingerprints); G-A's refit protocol bounds it. Features are unsmoothed, so no frame averages across the half boundary.

## Gate verdicts (Task 2)

- **Gate G-A:** ARI 0.2678 < 0.8 — **G-A FAILS**. (ARI = 0.2678; threshold >= 0.8; half-1 n=3802, half-2 n=3812).
- **Gate G-C:** CK at tau=1 is 0.0313 < 0.15 — **G-C PASSES** at the primary tau=1 (no fallback evaluated). (tau=1 CK = 0.0313; threshold < 0.15).
- No degenerate pooled state: every state is Viterbi-decoded with outgoing lag-1 pairs.
- Next step: At least one Task 2 gate fails (or a degenerate state was recorded); per the plan Task 3+ are cancelled and Task 5 documents the negative result. This record stands as computed; no parameters were tuned to pass.

## Pooled fit diagnostics

### Model A (full pooled fit) EM convergence

- converged (tol=0.0001): True
- iterations run: 181 (frozen n_iter=200)
- log-likelihood: first -50875.4245, final -42609.5671 (over 7614 frames; final/frame -5.5962).
- EM history entries recorded: 181; monotone non-decreasing: True.

### Model B (half-1 refit, G-A) EM convergence

- converged (tol=0.0001): True
- iterations run: 60 (frozen n_iter=200)
- log-likelihood: first -24514.6706, final -20642.0078 (over 3802 frames; final/frame -5.4292).
- EM history entries recorded: 60; monotone non-decreasing: True.

- State occupancy (pooled Viterbi frames, states 0..3): 1399/2191/1448/2576 (sum 7614); fractions 0.1837/0.2878/0.1902/0.3383.
- G-A half-2 occupancy under A: 721/1219/669/1203; under B: 602/1116/1317/777.
- Pooled mean/std (model A standardisation):

| feature | pooled mean | pooled sd |
|---|---|---|
| mean_signal | 0.0000 | 0.0975 |
| active_fraction | 0.1324 | 0.0427 |
| rss | 11.6060 | 3.4783 |
| participation_ratio | 0.2069 | 0.1004 |
| std_signal | 0.9807 | 0.1696 |

- Model A emission means (standardised space, rows = states 0..3):

| mean_signal | active_fraction | rss | participation_ratio | std_signal |
|---|---|---|---|---|
| -0.0969 | -0.5532 | -1.3594 | 0.5194 | -0.8479 |
| -0.1471 | -0.0189 | 0.8902 | -0.5982 | 0.5018 |
| 0.2292 | 1.2364 | 0.2048 | 0.8476 | 0.9242 |
| 0.0504 | -0.3891 | -0.1416 | -0.2541 | -0.5010 |

- Model A learned transition matrix (rows = from-state):

| to 0 | to 1 | to 2 | to 3 |
|---|---|---|---|
| 0.9440 | 0.0019 | 0.0260 | 0.0281 |
| 0.0003 | 0.9013 | 0.0142 | 0.0842 |
| 0.0281 | 0.0266 | 0.9297 | 0.0156 |
| 0.0155 | 0.0709 | 0.0116 | 0.9021 |

## Pooled kernel (lag-1 Viterbi)

Pooled lag-1 empirical kernel P(1) (rows = from-state 0..3; an all-zero row marks a degenerate state):

| to 0 | to 1 | to 2 | to 3 |
|---|---|---|---|
| 0.9484 | 0.0021 | 0.0236 | 0.0258 |
| 0.0005 | 0.9078 | 0.0119 | 0.0798 |
| 0.0264 | 0.0243 | 0.9353 | 0.0139 |
| 0.0136 | 0.0646 | 0.0113 | 0.9105 |

Pooled lag-1 counts (summed within bots):

| to 0 | to 1 | to 2 | to 3 |
|---|---|---|---|
| 1324 | 3 | 33 | 36 |
| 1 | 1980 | 26 | 174 |
| 38 | 35 | 1345 | 20 |
| 35 | 166 | 29 | 2341 |

- Stationary distribution of P(1): 0.1856/0.2916/0.1812/0.3417.

## Gate G-C detail

- tau=1: CK = 0.0313 (threshold < 0.15); P(1)^2 vs directly estimated P(2).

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

Task 2 outcome: G-A FAIL (ARI 0.2678 vs >= 0.8); G-C PASS (tau=1 CK 0.0313 vs < 0.15); degenerate states: none.
