# v5 condition-contrast benchmark — analysis

Pre-registration: `docs/superpowers/plans/2026-12-21-v5-condition-contrast.md`,
frozen at commit `3f7051c`. Arm decision (Task 1, `docs/analysis-v5-audit.md`):
**Arm S (synthetic) primary**; Arm V not executable. This doc records the
gate results in order. Scope label (mandatory): synthetic-arm results
benchmark *construction recovery under known ground truth*. Toy-arm results
additionally carry "toy generator, not BETSE/biology" labelling. Neither arm
licenses biological claims about xenobots.

Leakage disclosure (carried forward): pooled standardisation/training
includes halves used for fingerprints; the G-A refit protocol bounds it.

## Task 2 — Corpus generation (Arm S) + Gate G0

### Generator path: toy FHN fallback (automatic trigger, no discretion)

Frozen attempt order: (1) BETSE at pinned commit
`97b2b070e9b4ff8a6b4eecd484c81d3e80c369f7`, smoke-run the bundled circle
config; (2) on failure after documented attempts, the toy fallback triggers
automatically. Documented BETSE attempts (2026-12-21, Windows host):

1. `git clone https://github.com/LukasSeil/BETSE.git` →
   `fatal: repository 'https://github.com/LukasSeil/BETSE.git/' not found`
   (wrong guessed URL; the upstream repo is `betsee/betse`).
2. `git clone https://github.com/betsee/betse.git`, then
   `git fetch origin 97b2b070e9b4ff8a6b4eecd484c81d3e80c369f7` →
   `fatal: remote error: upload-pack: not our ref 97b2b070...`;
   `git cat-file -t 97b2b07...` → `could not get object info`.
3. GitHub API `GET /repos/betsee/betse/commits/97b2b070...` →
   HTTP 422 `{"message": "No commit found for SHA: 97b2b070..."}`.
   **The pinned commit does not exist in upstream `betsee/betse`**, so the
   pre-registered pinned smoke cannot be run as frozen.
4. Corroborating attempt at unpinned HEAD (BETSE 1.5.1, commit `4bba0624`):
   installed cleanly into a Python 3.11 venv (`pip install .`, exit 0) and
   the bundled circle config (`betse_test/_data/v0.5.0/yaml/sim_config.yaml`,
   note `_data` vs the plan's `data` path segment) ran headless to
   completion: `Simulation completed in 41.74 seconds`, producing
   `SIMS/sim_1.betse.gz` (300,817,739 raw bytes uncompressed) for a 1.0 s
   simulation at 0.1 s sampling = 10 recorded frames. Extrapolating to the
   frozen production spec (1,000 frames/recording = 100× the smoke steps,
   ~70 min/recording × 40 recordings ≈ 46 h) makes the BETSE corpus
   infeasible on this host. (Unpinned HEAD was not substituted for the
   pinned commit — that would itself break the freeze.)

The frozen fallback therefore fired automatically:
**corpus = toy FitzHugh–Nagumo generator** in `trace_atlas/synthetic.py`,
implemented exactly per the frozen equations/defaults, with no parameter
tuning after seeing G0.

### Toy corpus (frozen spec)

| Item | Value |
|---|---|
| Grid | 12×12 = 144 cells, von-Neumann periodic coupling |
| Equations | `dV = V − V³/3 − W + Icell + D·Σ(Vn−V) + N(0, 0.05√dt)`; `dW = 0.08(V + acell − 0.8W)` (Euler, zero initial V/W) |
| Per-cell parameters | `Icell ~ N(0.5, 0.35)`, `acell ~ N(0.7, 0.15)`, seeded per recording |
| Integration | dt = 0.1, 4,000 steps, record every 4 → 1,000 frames × 144 cells |
| Conditions | control D = 0.15 (seeds 1000–1019); blocked D = 0.015 (seeds 2000–2019) |
| Size | 20 recordings/condition, 40 total |

Storage: arrays gitignored under `data/raw/synthetic/`; reproducible via the
committed `scripts/generate_v5_corpus.py`. Manifest (per-file SHA-256,
seeds, config, G0 numbers, BETSE-smoke evidence): `data/v5-manifest.json`
(identical copy at `data/raw/synthetic/manifest.json`). Loading + G0:
`scripts/v5_analysis.py`.

### Gate G0 — synchrony contrast: PASS

Definition (frozen): pooled per condition = mean over recordings of the
per-recording mean pairwise Pearson correlation of per-cell z-scored traces;
contrast = |control − blocked| ≥ 0.20 required.

| Condition | Mean pairwise corr (pooled) | SD across recordings | Range |
|---|---|---|---|
| control (D=0.15) | 0.876139 | 0.036417 | 0.8006–0.9313 |
| blocked (D=0.015) | 0.445208 | 0.043357 | 0.3655–0.5576 |
| **contrast** | **0.430931** | | threshold 0.20 |

**G0 verdict: PASS (0.430931 ≥ 0.20).** The corpus proceeds to Task 3
(frozen HMM construction + G-A/G-C). No generator parameters were adjusted
after measuring G0; the implementation is the literal frozen equations.

## Task 3 — Frozen HMM construction + Gates G-A/G-C

**Scope label: toy-synthetic benchmark.** Synthetic-arm results benchmark *construction recovery under known ground truth*; toy-arm results additionally carry "toy generator, not BETSE/biology" labelling. Neither licenses biological claims about xenobots.

## Method (v4 frozen pipeline unchanged)

- Features: the five invariant collective features (mean_signal, active_fraction, rss, participation_ratio, std_signal), **unsmoothed**, from per-cell z-scored traces (the v4 ``frame_features`` input contract; v4 files ship z-scored, synthetic files store raw voltage, so per-cell population z-scoring is applied per recording first).
- Model A: GaussianHMM(n_components=4, covariance_type=diag, n_iter=200, tol=0.0001, random_state=0, init_params=stmc, min_covar=0.001) trained by EM on all recordings pooled as independent sequences (pooled standardisation inside `train_hmm`, stored with the model). Recordings used: 40/40; pooled frames: 40000.
- Decoding: Viterbi (`predict`) per recording. No macrostates.
- Pooled kernel: lag-1 Viterbi transition counts counted within each recording only and summed over recordings (no cross-recording transitions), row-normalised.
- Gate G-A (>= 0.8): model B trained via `train_hmm` on pooled temporal half-1 sequences (own pooled standardisation); each recording's half-2 frames decoded with A and with B; ARI over all pooled half-2 frames (half-1 n=20000, half-2 n=20000).
- Gate G-C (< 0.15): pooled CK error ||P(1)^2 - P(2)||_inf on Viterbi sequences; the single pre-declared fallback tau=2 (||P(2)^2 - P(4)||_inf) is evaluated once, only if tau=1 fails.
- Leakage disclosure: pooled standardisation/training of model A includes all frames (including halves later used for fingerprints); G-A's refit protocol bounds it. Features are unsmoothed, so no frame averages across the half boundary.

## Gate verdicts (Task 3)

- **Gate G-A:** ARI 0.9266 >= 0.8 — **G-A PASSES**. (ARI = 0.9266; threshold >= 0.8; half-1 n=20000, half-2 n=20000).
- **Gate G-C:** CK at tau=1 is 0.0058 < 0.15 — **G-C PASSES** at the primary tau=1 (no fallback evaluated). (tau=1 CK = 0.0058; threshold < 0.15).
- No degenerate pooled state: every state is Viterbi-decoded with outgoing lag-1 pairs.
- G-C caveat (carried from v4): a CK pass on Viterbi-decoded sequences is weak evidence — HMM-decoded kernels are sticky (high self-transition mass), which makes ||P(1)^2 − P(2)|| small almost regardless of true Markovianity of the underlying process. G-C is reported, not a primary positive-claim gate.

## Pooled fit diagnostics

### Model A (full pooled fit) EM convergence

- converged (tol=0.0001): True
- iterations run: 11 (frozen n_iter=200)
- log-likelihood: first -232025.7949, final -73231.3925 (over 40000 frames; final/frame -1.8308).
- EM history entries recorded: 11; monotone non-decreasing: False.

### Model B (half-1 refit, G-A) EM convergence

- converged (tol=0.0001): True
- iterations run: 66 (frozen n_iter=200)
- log-likelihood: first -123340.5610, final -30039.0040 (over 20000 frames; final/frame -1.5020).
- EM history entries recorded: 66; monotone non-decreasing: True.

- State occupancy (pooled Viterbi frames, states 0..3): 22304/5677/11461/558 (sum 40000); fractions 0.5576/0.1419/0.2865/0.0140.
- G-A half-2 occupancy under A: 12580/2420/5000/0; under B: 12882/5073/2045/0.
- Pooled mean/std (model A standardisation):

| feature | pooled mean | pooled sd |
|---|---|---|
| mean_signal | 0.0000 | 0.8143 |
| active_fraction | 0.2433 | 0.3035 |
| rss | 11.4608 | 3.5568 |
| participation_ratio | 0.6727 | 0.2259 |
| std_signal | 0.4808 | 0.3252 |

- Model A emission means (standardised space, rows = states 0..3):

| mean_signal | active_fraction | rss | participation_ratio | std_signal |
|---|---|---|---|---|
| 0.0908 | -0.1330 | -0.2765 | -0.6931 | 0.5641 |
| 1.5408 | 1.9535 | 1.1398 | 0.8792 | -0.6268 |
| -1.0383 | -0.8017 | -0.2813 | 1.0035 | -0.9946 |
| 2.0189 | 1.9007 | 5.2312 | -1.8753 | 4.2801 |

- Model A learned transition matrix (rows = from-state):

| to 0 | to 1 | to 2 | to 3 |
|---|---|---|---|
| 0.9748 | 0.0110 | 0.0142 | 0.0000 |
| 0.0427 | 0.9573 | 0.0000 | 0.0000 |
| 0.0287 | 0.0000 | 0.9713 | 0.0000 |
| 0.0359 | 0.0000 | 0.0000 | 0.9641 |

## Pooled kernel (lag-1 Viterbi)

Pooled lag-1 empirical kernel P(1) (rows = from-state 0..3; an all-zero row marks a degenerate state):

| to 0 | to 1 | to 2 | to 3 |
|---|---|---|---|
| 0.9749 | 0.0110 | 0.0141 | 0.0000 |
| 0.0427 | 0.9573 | 0.0000 | 0.0000 |
| 0.0286 | 0.0000 | 0.9714 | 0.0000 |
| 0.0358 | 0.0000 | 0.0000 | 0.9642 |

Pooled lag-1 counts (summed within recordings):

| to 0 | to 1 | to 2 | to 3 |
|---|---|---|---|
| 21714 | 245 | 315 | 0 |
| 242 | 5432 | 0 | 0 |
| 328 | 0 | 11126 | 0 |
| 20 | 0 | 0 | 538 |

- Stationary distribution of P(1): 0.5709/0.1472/0.2819/0.0000.

## Gate G-C detail

- tau=1: CK = 0.0058 (threshold < 0.15); P(1)^2 vs directly estimated P(2).

## Per-recording record

| recording | condition | seed | cells | frames | error |
|---|---|---|---|---|---|
| control_1000 | control | 1000 | 144 | 1000 | |
| control_1001 | control | 1001 | 144 | 1000 | |
| control_1002 | control | 1002 | 144 | 1000 | |
| control_1003 | control | 1003 | 144 | 1000 | |
| control_1004 | control | 1004 | 144 | 1000 | |
| control_1005 | control | 1005 | 144 | 1000 | |
| control_1006 | control | 1006 | 144 | 1000 | |
| control_1007 | control | 1007 | 144 | 1000 | |
| control_1008 | control | 1008 | 144 | 1000 | |
| control_1009 | control | 1009 | 144 | 1000 | |
| control_1010 | control | 1010 | 144 | 1000 | |
| control_1011 | control | 1011 | 144 | 1000 | |
| control_1012 | control | 1012 | 144 | 1000 | |
| control_1013 | control | 1013 | 144 | 1000 | |
| control_1014 | control | 1014 | 144 | 1000 | |
| control_1015 | control | 1015 | 144 | 1000 | |
| control_1016 | control | 1016 | 144 | 1000 | |
| control_1017 | control | 1017 | 144 | 1000 | |
| control_1018 | control | 1018 | 144 | 1000 | |
| control_1019 | control | 1019 | 144 | 1000 | |
| blocked_2000 | blocked | 2000 | 144 | 1000 | |
| blocked_2001 | blocked | 2001 | 144 | 1000 | |
| blocked_2002 | blocked | 2002 | 144 | 1000 | |
| blocked_2003 | blocked | 2003 | 144 | 1000 | |
| blocked_2004 | blocked | 2004 | 144 | 1000 | |
| blocked_2005 | blocked | 2005 | 144 | 1000 | |
| blocked_2006 | blocked | 2006 | 144 | 1000 | |
| blocked_2007 | blocked | 2007 | 144 | 1000 | |
| blocked_2008 | blocked | 2008 | 144 | 1000 | |
| blocked_2009 | blocked | 2009 | 144 | 1000 | |
| blocked_2010 | blocked | 2010 | 144 | 1000 | |
| blocked_2011 | blocked | 2011 | 144 | 1000 | |
| blocked_2012 | blocked | 2012 | 144 | 1000 | |
| blocked_2013 | blocked | 2013 | 144 | 1000 | |
| blocked_2014 | blocked | 2014 | 144 | 1000 | |
| blocked_2015 | blocked | 2015 | 144 | 1000 | |
| blocked_2016 | blocked | 2016 | 144 | 1000 | |
| blocked_2017 | blocked | 2017 | 144 | 1000 | |
| blocked_2018 | blocked | 2018 | 144 | 1000 | |
| blocked_2019 | blocked | 2019 | 144 | 1000 | |

Recordings entering the pooled fit: 40/40 (recording-level errors recorded above, denominator 40). Pooled frames: 40000.

Task 3 outcome (toy-synthetic benchmark): G-A PASS (ARI 0.9266 vs >= 0.8); G-C PASS (tau=1 CK 0.0058 vs < 0.15); degenerate states: none. No parameters were tuned to pass.

## Task 4 — Condition recovery (Gate G-B) + Arm V

**Scope label: toy-synthetic benchmark.** Synthetic-arm results benchmark *construction recovery under known ground truth*; toy-arm results additionally carry "toy generator, not BETSE/biology" labelling. Neither licenses biological claims about xenobots.

## Method (frozen definition, no tuning after seeing numbers)

- Fingerprint per recording: HMM occupancy (4) + lag-1 kernel (4x4) from full-model (model A) Viterbi labels; a state never left in a recording keeps an all-zero kernel row. Distance d = L1(occupancy) + L1(kernel).
- Gate G-B (PRIMARY): leave-one-recording-out nearest-centroid accuracy (centroids from training folds ONLY, 19 own-condition + 20 other-condition recordings per fold; fingerprint model itself pooled-unsupervised, disclosed) >= 0.9, AND median cross-condition fingerprint distance >= 2.0x median within-condition split-half distance. Both required. Ties break toward the first condition in sorted order.
- Cross-condition distances: every unordered control x blocked fingerprint pair. Within-condition split-half distances: per recording, distance between its temporal-half fingerprints (floor split), each half decoded separately by the fixed full model A.
- Denominator: 40 recordings; recordings used: 40; recording-level errors: 0 (counted as failures, listed below if any).
- Leakage disclosure (carried forward): pooled standardisation/training of model A includes all frames (including halves later used for fingerprints); G-A's refit protocol bounds it. LORO centroids exclude the held-out recording.

## Gate G-B verdict (primary)

| Quantity | Value | Frozen threshold |
|---|---|---|
| LORO nearest-centroid accuracy | 1.0000 (40/40) | >= 0.9 |
| Median cross-condition fingerprint distance (n=400 pairs) | 2.5707 | >= 2.0x median within |
| Median within-condition split-half distance (n=40) | 1.2930 | (baseline) |
| Ratio (cross / within) | 1.9881 | >= 2.0 |

**G-B FAILS.** Accuracy = 1.0000 (40/40); median cross-condition distance = 2.5707; median within-condition split-half distance = 1.2930; ratio = 1.9881. Primary positive additionally requires G0 + G-A, recorded in the Task 2/3 sections above.

## Arm V (secondary, Varley behaviour) — skipped-by-audit

**Arm V is skipped-by-audit and was not run.** The Task 1 audit (`docs/analysis-v5-audit.md`, Arm V section) froze no per-bot behaviour metric: no speed/velocity/displacement/trajectory column exists in the Varley supplement (`results.zip` headers inventoried there) or paper, and the supplement ships no raw movies or trajectories from which one could be derived. No proxy metric was invented here; Arm V is recorded as not executable, not as a null correlation.

## Appendix — exploratory comparator (cannot overturn primary verdict)

**Exploratory only.** v1 band-kernel fingerprint at lag 10 (per-recording pooled tertiles over the full recording; 3-band occupancy + lag-10 kernel pooled over cells; temporal halves share the full-recording band definition), evaluated under the identical LORO nearest-centroid / cross-vs-split-half protocol. This comparator is labelled exploratory and cannot overturn the primary G-B verdict above, in either direction.

- Exploratory LORO accuracy: 1.0000 (40/40).
- Exploratory median cross-condition distance: 0.7738 (n=400 pairs); median within-condition split-half distance: 0.2404 (n=40); ratio: 3.2193.
- Exploratory comparator meets the same two numerical thresholds (exploratory only; does not change the primary verdict); primary verdict unchanged.

## Per-recording LORO predictions (primary)

| recording | true condition | predicted | correct |
|---|---|---|---|
| control_1000 | control | control | yes |
| control_1001 | control | control | yes |
| control_1002 | control | control | yes |
| control_1003 | control | control | yes |
| control_1004 | control | control | yes |
| control_1005 | control | control | yes |
| control_1006 | control | control | yes |
| control_1007 | control | control | yes |
| control_1008 | control | control | yes |
| control_1009 | control | control | yes |
| control_1010 | control | control | yes |
| control_1011 | control | control | yes |
| control_1012 | control | control | yes |
| control_1013 | control | control | yes |
| control_1014 | control | control | yes |
| control_1015 | control | control | yes |
| control_1016 | control | control | yes |
| control_1017 | control | control | yes |
| control_1018 | control | control | yes |
| control_1019 | control | control | yes |
| blocked_2000 | blocked | blocked | yes |
| blocked_2001 | blocked | blocked | yes |
| blocked_2002 | blocked | blocked | yes |
| blocked_2003 | blocked | blocked | yes |
| blocked_2004 | blocked | blocked | yes |
| blocked_2005 | blocked | blocked | yes |
| blocked_2006 | blocked | blocked | yes |
| blocked_2007 | blocked | blocked | yes |
| blocked_2008 | blocked | blocked | yes |
| blocked_2009 | blocked | blocked | yes |
| blocked_2010 | blocked | blocked | yes |
| blocked_2011 | blocked | blocked | yes |
| blocked_2012 | blocked | blocked | yes |
| blocked_2013 | blocked | blocked | yes |
| blocked_2014 | blocked | blocked | yes |
| blocked_2015 | blocked | blocked | yes |
| blocked_2016 | blocked | blocked | yes |
| blocked_2017 | blocked | blocked | yes |
| blocked_2018 | blocked | blocked | yes |
| blocked_2019 | blocked | blocked | yes |

Task 4 outcome (toy-synthetic benchmark): G-B FAIL (accuracy 1.0000 vs >= 0.9; ratio 1.9881 vs >= 2.0); Arm V skipped-by-audit; exploratory band comparator accuracy 1.0000 (labelled exploratory, cannot overturn). No parameters were tuned to pass.
