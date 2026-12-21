# v4 HMM Temporal States Implementation Plan (Pre-registered)

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Test whether hidden-Markov temporal regimes of xenobot calcium activity are reproducible states — decoded with temporal context instead of per-frame clustering — under parameters frozen in this document before any v4 analysis runs.

**Architecture:** One diagonal-covariance Gaussian HMM (4 states) trained by EM on all 28 recordings pooled (shared emissions/transitions, per-bot independent sequences), emitting the five invariant per-frame features (unsmoothed, pooled-standardised). Viterbi decoding per bot gives a temporal state sequence; per-bot kernels/occupancies in that shared 4-state space are the fingerprints. A synthetic-recovery gate (G0) validates the implementation before any real-data gate is interpreted.

**Tech Stack:** Python 3.13, numpy, **hmmlearn ≥0.3,<0.4** (new dependency — declared here, before outcomes, so EM correctness is a library property, not a research variable; pulls scikit-learn/scipy transitively), existing Sigma.js frontend (unchanged schema).

**Spec:** `RESEARCH.md` §9–§11 (v1 pooled-band success; v2/v3 collective-state failures), `docs/analysis-v2-validation.md`, `docs/analysis-v3.md`. This plan supersedes the v3 plan's Tasks 3–4, cancelled after G-A/G-C failed.

## Why temporal states (evidence this plan answers)

- v2 per-bot k-means microstates: split-half macro ARI median 0.06 — per-frame labels flicker and halves disagree.
- v3 shared codebook (still per-frame assignment): codebook stability ARI 0.45, pooled CK 0.26 — pooling fixed estimation noise but not the absence of temporal context; a frame's label knew nothing of its neighbours.
- An HMM's posterior/Viterbi label uses the whole sequence: brief excursions that don't fit any regime's dynamics get absorbed, regimes must persist according to learned transitions. That is exactly Levin's "neighbourhood" intuition (a walk that *ends up somewhere*), and it is the one construction dimension not yet tried.
- What HMMs do **not** fix: if the recordings are short/autocorrelated enough that no regime structure exists at any accessible timescale, G-A/G-C will fail again — an acceptable, pre-registered outcome.

## Pre-registered parameters (FROZEN — committed before any v4 code or analysis runs)

| Parameter | Frozen value | Rationale recorded *before* seeing v4 outcomes |
|---|---|---|
| Features | v2 five invariant features, **unsmoothed** | HMM transitions replace v3's ad-hoc smoothing; smoothing + HMM would double-count temporal context |
| Standardisation | Pooled mean/std over all 7,614 frames (fit inside training, stored with model) | One shared observation space; disclosed leakage pattern as v3 (G-A refit bounds it) |
| Model | `GaussianHMM(n_components=4, covariance_type="diag", n_iter=200, tol=1e-4, random_state=0, init_params="stmc", min_covar=1e-3)` | 4 states ≈ 1,900 frames/state pooled; diag covariance robust at this N; all other values are hmmlearn defaults made explicit |
| Training data | All 28 bots pooled as independent sequences (`fit(X, lengths)`); no cross-bot transitions | Recordings independent; shared emissions/transitions are the pooling that stabilises definitions |
| Decoding | Viterbi (`predict`), per bot | Hard labels feed existing kernel/playback machinery unchanged |
| Kernel | Lag-**1** Viterbi transition counts per bot (`microstate_kernel`), pooled kernel likewise | HMM states are already temporal; lag-1 is their native scale (v2/v3 lag problems came from per-frame labels) |
| CK fallback | τ=**2** primary-lag recheck, **once**, only if τ=1 fails G-C | Declared now; no other τ may be tried |
| Macrostates | **None** in primary analysis — HMM states are the neighbourhoods | v2/v3 macro-lumping was a failure surface; removing a layer isolates the temporal-states hypothesis |
| Fingerprint (per bot) | State occupancy (4-vector) + transition kernel (4×4), shared labels | Alignment-free by construction |
| Fingerprint distance | d = L1(occupancy) + L1(kernel), same frozen form as v3 | No metric shopping |
| Seeds | **0** everywhere | Reproducibility |
| Dependency | `hmmlearn>=0.3,<0.4` in new `requirements.txt` (with numpy) | Declared pre-outcome; EM correctness outsourced to a tested library |

**Anti-tuning commitments:** (1) No parameter above changes after the Task 0 freeze commit. (2) n_components ∈ {3, 5} may appear only in a labelled exploratory appendix and cannot overturn the primary verdict. (3) All 28 bots in every gate; errors count as failures, denominator 28. (4) Synthetic G0 must pass before real-data gates are interpreted — a G0 failure invalidates the implementation, not the hypothesis.

## Gates (pre-registered; thresholds carried from v2/v3)

- **G0 Synthetic recovery (validity gate, before real data):** simulate 28 sequences × 250 frames from a known 4-state diagonal Gaussian HMM (test-local generator, seeded; emissions/transitions of comparable scale to pooled features), train the frozen configuration, decode: ARI(decoded, true) ≥ **0.80** AND transition-matrix L1 error ≤ **0.20** (label-permutation-aligned). Fail → fix implementation; real-data results void until G0 passes.
- **G-A Stability ≥ 0.80:** train model A on all 28 full recordings; train model B on pooled temporal half-1 of each bot; decode half-2 frames with both; ARI ≥ 0.80. (Each model carries its own pooled standardisation, as v3.)
- **G-C Markovianity < 0.15:** pooled ‖P(1)² − P(2)‖∞ < 0.15 on Viterbi sequences; single declared τ=2 fallback (‖P(2)² − P(4)‖∞) if τ=1 fails.
- **G-B Fingerprint reproducibility:** median within-bot split-half distance (temporal halves, fixed full model) < 0.5 × median cross-bot pairwise distance. Honest-null caveat from v3 stands: same-preparation bots may simply not differ.
- **Decision rule:** G0 pass + G-A + G-C + G-B pass → Task 4 (datasets/UI). Any real-data gate fail → stop, Task 5 documents it. No retries within this plan.

## Global Constraints

- Pre-registration integrity: this table is committed (Task 0) before v4 code exists; post-freeze parameter changes label the run exploratory.
- Raw data stays gitignored in `data/raw/` (CC BY-NC); derived aggregates only, with attribution. Fetch via `scripts/fetch_calcium.py` only.
- Dependencies: numpy + hmmlearn≥0.3,<0.4 only (declared above); recorded in `requirements.txt`.
- TDD for new module functions (synthetic G0 test is the centrepiece). Full existing suite (79 tests) stays green at every boundary.
- Leakage disclosure (carried from v3): pooled standardisation/training includes halves later used for fingerprints; G-A's refit protocol bounds it and every doc repeats the disclosure.
- Every claim ships with its baseline (split-half / cross-bot / synthetic) in the same table.

## Review Focus

- hmmlearn `init_params="stmc"` + `random_state=0` determinism across versions within the pinned range — G0 synthetic test is the tripwire if behaviour drifts.
- EM non-convergence within n_iter=200 on pooled data: `monitor_` must be recorded in the analysis doc; silent truncation = finding.
- Viterbi hard counts vs posterior expected counts: hard-count bias (over-persistence) is a known distortion — CK gate G-C is the check; do not switch estimators post hoc.
- Degenerate state (never decoded by Viterbi on real data): pooled kernel row may be all-zero → recorded as gate-relevant failure, denominator stays 28, no silent k reduction.
- Smoothing removal: unsmoothed features + HMM emissions may chase single-frame outliers (rss spikes) — G-A will show it if so; no ad-hoc clipping permitted post-freeze (min_covar is the only guard, frozen).

## File Structure

- Create: `requirements.txt` (numpy; hmmlearn>=0.3,<0.4), `trace_atlas/hmm_states.py` (frozen config + train/decode wrappers).
- Create: `scripts/v4_analysis.py` → `docs/analysis-v4.md` (G0 record, pooled model, G-A, G-C, G-B, exploratory appendix).
- Create (conditional): `scripts/generate_v4.py` → `data/v4.json` (existing schema; states = HMM states, community = state id so existing colour-by-community renders each state its own colour; see Task 4).
- Modify (conditional): `app.js` (optional v4 fetch + optgroup only).
- Test: `tests/test_hmm_states.py` (G0 synthetic centrepiece + interface tests).
- Modify: `README.md`, `RESEARCH.md` §12.

---

### Task 0: Freeze pre-registration

- [ ] Step 1: Commit this plan + README roadmap link **before** writing v4 code or running v4 analysis (`pip install hmmlearn` environment prep is allowed — it changes no data outcomes). Commit hash = pre-registration timestamp.

### Task 1: HMM wrapper + synthetic recovery gate (G0)

**Files:** Create `requirements.txt`, `trace_atlas/hmm_states.py`; Test `tests/test_hmm_states.py`.

**Interfaces:**
- Consumes: `frame_features` (v2), observations as list of per-bot (frames×5) arrays.
- Produces: `HMM_CONFIG` dict exactly as frozen; `train_hmm(sequences) -> (model, mean, sd)` (pooled standardisation inside; concatenates with lengths for `fit`); `decode_hmm(model, mean, sd, X) -> np.ndarray` (Viterbi); re-exports nothing else. `requirements.txt` lists `numpy` and `hmmlearn>=0.3,<0.4`.

- [ ] Step 1: Write failing tests — G0 synthetic recovery (seeded known-HMM generator in the test file: 28×250 frames, 4 diag-Gaussian states; assert ARI ≥ 0.80 permutation-free and aligned transition L1 ≤ 0.20); `train_hmm` on tiny sequences returns model with expected config attributes; decode of a constant sequence returns a single repeated label.
- [ ] Step 2: Run `pytest tests/test_hmm_states.py -q` — expect FAIL (module missing / hmmlearn absent).
- [ ] Step 3: `pip install "hmmlearn>=0.3,<0.4"`; implement wrapper exactly per frozen config; write `requirements.txt`.
- [ ] Step 4: Run full suite — PASS (79 prior + new). **Gate G0 evaluated here against its frozen thresholds.** Commit.

### Task 2: Pooled fit + Gates G-A / G-C

**Files:** Create `scripts/v4_analysis.py`, `docs/analysis-v4.md` (generated).

**Interfaces:** Consumes Task 1 wrapper + raw series; produces pooled model diagnostics (log-likelihood/monitor, state occupancy, pooled kernel), G-A ARI, G-C CK at τ=1 (τ=2 once if failed), all recorded in `docs/analysis-v4.md`; importable functions for Task 3 reuse (same pattern as v3).

- [ ] Step 1: Implement pooled training on all 28 bots (unsmoothed features, pooled standardisation, frozen config); record convergence monitor.
- [ ] Step 2: G-A protocol (half-1 pooled model B vs full model A on half-2 frames, each with own standardisation, ARI). G-C pooled CK τ=1 (+τ=2 fallback once if triggered).
- [ ] Step 3: Run, write `docs/analysis-v4.md` with exact numbers. **Gate check:** G-A < 0.80 or G-C fail at both τ → stop to Task 5. Commit either way.

### Task 3: Fingerprints + Gate G-B

**Files:** Modify `scripts/v4_analysis.py`; append to `docs/analysis-v4.md`.

**Interfaces:** Consumes Task 2 pooled model + Viterbi sequences; produces per-bot occupancy/kernel fingerprints, split-half vs cross-bot distances, G-B verdict; exploratory appendix (n_components 3 and 5, G-B metric only, labelled non-verdict).

- [ ] Step 1: Implement frozen fingerprint + distance; compute within-bot split-half (temporal halves, fixed full model) and all pairwise cross-bot distances; evaluate G-B.
- [ ] Step 2: Exploratory appendix only if primary G-B evaluated (pass or fail): n=3/n=5 refits with identical protocol, labelled exploratory.
- [ ] **Gate check:** G-B pass required for Task 4. Fail → Task 5. Commit either way.

### Task 4: v4 datasets + UI (ONLY if G0 + G-A + G-C + G-B all pass)

**Files:** Create `scripts/generate_v4.py` → `data/v4.json`; Modify `app.js` (optional v3-style load + optgroup).

**Interfaces:** Existing schema. `states` = HMM states 1–4, **community = state id** (so existing colour-by-community renders each neighbourhood its own colour — no macrostates, no frontend logic change); positions: four states on a circle; `kernel` = per-bot lag-1 Viterbi kernel; `run` = full Viterbi sequence; `source` records frozen config + Varley citation/CC BY-NC + convergence monitor.

- [ ] Step 1: Generate + schema asserts (row sums incl. degenerate-state guard, 28 datasets, run labels ⊆ states).
- [ ] Step 2: Wire `app.js`; browser-verify one bot (walk dwells in regimes; hiding a state shows excursion structure in Schur vs sampled).
- [ ] Step 3: Full pytest + browser pass. Commit.

### Task 5: Docs + ship (positive or negative)

**Files:** Modify `README.md`, `RESEARCH.md` §12.

- [ ] Step 1: State outcome with exact gate numbers (G0/G-A/G-C/G-B), pre-registration context (freeze commit hash), and honest-null caveat. Link `docs/analysis-v4.md`.
- [ ] Step 2: Commit + push (project pattern, controller-dispatched at handoff); verify remote HEAD; report.

---

## Self-review notes (resolved during writing)

- Coverage: the one untried construction dimension (temporal decoding) is the hypothesis; pooled training + shared labels import v3's stability lesson; G0 protects against implementation-faith negatives which v2/v3 reviewers had to audit by hand.
- Frozen-parameter audit: every value above is either inherited from a prior measured diagnostic (τ window, feature set, gates, distance) or a declared default made explicit (hmmlearn config) — nothing is tuned on v4 outcomes, which do not yet exist.
- Proportion: 5 tasks + freeze; Task 4 conditional and schema-reusing. No EM implementation is written by hand — library choice declared in Global Constraints before outcomes.
