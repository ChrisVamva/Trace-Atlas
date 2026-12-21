# v2 Neighbourhoods Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Replace the autocorrelation-dominated lag-1 pooled band kernel with collective microstate/macrostate ("neighbourhood") kernels at a validated lag time, so different bots are reproducibly distinguishable and Hoffman's neighbourhood question becomes askable of real data.

**Architecture:** Diagnostics first (lag sweep + split-half baseline), then per-frame collective features, microstate clustering, spectral macrostates, cross-bot fingerprints — each behind a kill gate — and only then a v2 dataset format that reuses the existing v0/v1 JSON schema (states = microstates, community = macrostate, run = per-frame label sequence), so the frontend needs no structural change.

**Tech Stack:** Python 3.13 + numpy only (no sklearn/deeptime unless Gate G2 fails and a task explicitly re-plans); existing Sigma.js frontend unchanged in structure.

**Spec:** `RESEARCH.md` §3 (mode A vs B), §9 (v1 limitation); measured lag diagnostic below.

## Global Constraints

- Raw Varley et al. (2025) data stays in gitignored `data/raw/`; only derived aggregates are committed, with CC BY-NC attribution (existing `scripts/fetch_calcium.py` is the only fetch path).
- No new dependencies beyond numpy without a gate decision recorded in the task.
- TDD for every new Python function: failing test first, watched fail, then implement.
- Existing v0/v1 datasets and their JSON schema remain regression-safe; v2 datasets must fit `{states:[{id,label,community,x,y}], kernel, stationary, run}` plus optional `source`.
- All randomness seeded (numpy `default_rng(seed)` with the seed recorded in output JSON); no unseeded clustering.
- Every quantitative claim ships with its split-half or bootstrap baseline in the same output — no bare distances.
- Python remains the tested reference for trace maths; JS mirrors only what tests pin.

## Measured diagnostic (2026-12-21, all 28 bots, per-cell tertile bands)

| lag τ (frames) | mean kernel diagonal | mean cross-bot kernel L1 distance |
|---:|---:|---:|
| 1 | 0.868 | 0.114 |
| 2 | 0.740 | 0.209 |
| 5 | 0.547 | 0.308 |
| 10 | 0.456 | 0.307 |
| 20 | 0.396 | 0.293 |
| 40 | 0.357 | 0.269 |
| 80 | 0.320 | 0.272 |

Diagonal at large τ approaches 1/3 (tertile chance level): stickiness is frame-rate autocorrelation, not structure. Cross-bot distance peaks at τ≈5–10. **Unknown:** whether that distance exceeds within-bot split-half noise (Gate G1).

## Review Focus

- τ ≥ n_frames/2 for the shortest recording (156 frames) leaves almost no transitions — kernels become noise that *looks* distinguishable. Guard in Task 1; test pins it.
- k microstates too large for ~150–288 frames: empty clusters, all-zero kernel rows. Guard + test in Task 3.
- Macrostate labels are arbitrary per bot (permutation): comparing bot A's macro 1 to bot B's macro 1 as if aligned is the classic silent error. Task 5 aligns by stationary mass and documents the ambiguity; UI (Task 6) never labels macros with cross-bot identity claims.
- Clustering nondeterminism across numpy versions/seeds producing different neighbourhoods run-to-run: seeded RNG + synthetic-blob recovery test in Task 3.
- Observer window over microstates whose hidden block never returns ((I−c) singular): existing Python `ValueError` + JS error path must surface, not hang or fabricate. Covered by existing kernel tests; Task 6 adds one browser check on a v2 dataset.

## File Structure

- Modify: `trace_atlas/calcium.py` — generalise `transition_counts` with `lag`; add `kernel_distance`, `pooled_sampled_counts` already present.
- Create: `trace_atlas/collective.py` — per-frame collective features from a cells×frames matrix.
- Create: `trace_atlas/microstates.py` — deterministic PCA (numpy SVD), seeded k-means, microstate kernel, spectral macrostates.
- Create: `scripts/lag_sweep.py` — Task 1 diagnostic + split-half baselines → `docs/analysis-lag-sweep.md` (generated, committed as the record).
- Create: `scripts/generate_v2.py` — builds `data/v2.json` in the existing schema + per-dataset validation metadata.
- Create: `docs/analysis-v2-validation.md` — generated validation record (CK, split-half ARI, fingerprint distances). Committed; negative results included verbatim.
- Modify: `app.js` — load `data/v2.json` as a third dataset group; no other structural change.
- Create: `tests/test_collective.py`, `tests/test_microstates.py`; extend `tests/test_calcium.py`.
- Modify: `README.md` (v2 result + limitation, whatever the outcome), `RESEARCH.md` §10 (v2 status).

---

### Task 1: Lag generalisation + diagnostic with split-half baseline

**Files:**
- Modify: `trace_atlas/calcium.py` (`transition_counts`)
- Create: `scripts/lag_sweep.py`
- Test: `tests/test_calcium.py` (extend)

**Interfaces:**
- Consumes: existing `band_indices(traces)`; raw series in `data/raw/calcium_data/`.
- Produces: `transition_counts(bands, n_bands=3, lag=1) -> np.ndarray`; `kernel_distance(a, b) -> float` (L1 over all entries); `docs/analysis-lag-sweep.md` with, per τ ∈ {1,2,5,10,20,40}: mean diagonal, cross-bot distance distribution, within-bot split-half distance distribution (same bot, first/second half of frames, distance between the two half-kernels).

- [ ] Step 1: Write failing tests — lag-2 counts on a hand-checked 2×6 band matrix; `lag=0` and `lag >= n_frames` raise `ValueError`; `kernel_distance` symmetry/zero-on-identical.
- [ ] Step 2: Run `pytest tests/test_calcium.py -q` — expect FAIL (unexpected `lag` kwarg / missing function).
- [ ] Step 3: Implement `lag` in `transition_counts` via `bands[:, :-lag]` vs `bands[:, lag:]`; add `kernel_distance`.
- [ ] Step 4: Run tests — PASS.
- [ ] Step 5: Write `scripts/lag_sweep.py` (reads `data/raw/`, writes `docs/analysis-lag-sweep.md`); run it.
- [ ] **Gate G1:** pick candidate τ window where median cross-bot distance ≥ 2× median split-half distance. If no τ satisfies this, mode-A fingerprints are noise: record it, skip to Task 2 (collective mode becomes primary, not optional), and note the change in the analysis doc. Commit either way.

### Task 2: Collective per-frame features

**Files:**
- Create: `trace_atlas/collective.py`
- Test: `tests/test_collective.py`

**Interfaces:**
- Consumes: `traces` cells×frames float array (per-cell z-scored, as shipped).
- Produces: `frame_features(traces) -> dict[str, np.ndarray]`, one array per frame, keys exactly: `mean_signal` (mean over cells), `active_fraction` (fraction of cells with z > 1), `rss` (root-sum-square over cells — the co-fluctuation measure used by Varley et al.), `participation_ratio` ((Σz²)² / (n_cells·Σz⁴), guard zero frame → 0.0), `std_signal` (std over cells). All bot-invariant (computable regardless of which/how many cells), which is what makes cross-bot comparison meaningful later.

- [ ] Step 1: Write failing tests on a 3×4 hand-checked matrix — each key's values computed by hand in the test; all-zero frame gives `participation_ratio == 0.0`, no NaN anywhere.
- [ ] Step 2: Run `pytest tests/test_collective.py -q` — expect FAIL (module missing).
- [ ] Step 3: Implement the five features in numpy, vectorised over frames.
- [ ] Step 4: Run tests — PASS. Commit.

### Task 3: Microstates (features → labels → kernel)

**Files:**
- Create: `trace_atlas/microstates.py`
- Test: `tests/test_microstates.py`

**Interfaces:**
- Consumes: feature matrix `X` (frames × features) from Task 2, or raw traces with `mode="pca"`.
- Produces: `standardise(X) -> np.ndarray` (column z-score, zero-variance column → zeros); `pca_reduce(X, n_components) -> (scores, components)` via SVD; `kmeans_labels(X, k, seed=0, n_init=4) -> np.ndarray` deterministic Lloyd's algorithm; `microstate_kernel(labels, k, lag) -> np.ndarray` (counts via the same lag logic as Task 1, counts matrix returned alongside); guards: `k < 2`, `k > n_frames // 10`, or any empty cluster after convergence → `ValueError` with the offending numbers.

- [ ] Step 1: Write failing tests — two well-separated synthetic blobs (seeded) recovered with ≥95% label agreement up to permutation (compare via pairwise co-membership, permutation-free); same seed → identical labels across two calls; `k` too large raises.
- [ ] Step 2: Run tests — expect FAIL (module missing).
- [ ] Step 3: Implement SVD-PCA and seeded k-means (k-means++ style init from `default_rng(seed)`; best of `n_init` by inertia).
- [ ] Step 4: Run tests — PASS.
- [ ] **Gate G2:** run both modes (`invariant` features vs `pca` on raw cells) on 3 bots; if invariant-mode kernels are degenerate (empty clusters at sane k, or split-half ARI < 0.5 in Task 4's check) and pca-mode is not, switch default and record why. Commit.

### Task 4: Macrostates (neighbourhoods) + validation

**Files:**
- Modify: `trace_atlas/microstates.py`
- Create: `scripts/validate_v2.py` → `docs/analysis-v2-validation.md`
- Test: `tests/test_microstates.py` (extend)

**Interfaces:**
- Consumes: microstate kernel `P` (k×k, row-stochastic, from Task 3) at lag τ.
- Produces: `macrostates(P, n_macro) -> np.ndarray` — spectral lumping: top `n_macro` right eigenvectors of `P` (by |eigenvalue|, excluding the trivial constant eigenvector handled per PCCA caveat), k-means (Task 3, seed fixed) in that embedding, returns community id per microstate; `chapman_kolmogorov_error(P_tau, P_2tau, k) -> float` — ‖P(τ)^k − P(kτ)‖∞ with the coarse-grained (macro-lumped) version used when comparing across lags; validation script reports per bot: CK error at τ candidate from G1, split-half macro stability (ARI between halves, implemented directly), implied timescales −τ/ln|λᵢ| for the leading eigenvalues.

- [ ] Step 1: Write failing tests — block-diagonal-ish synthetic kernel (2 blocks, weak coupling) lumps into exactly the 2 blocks (permutation-free check); CK error of a perfectly Markovian synthetic chain (simulated from a known 4-state kernel with numpy) < 0.05 at its true lag.
- [ ] Step 2: Run tests — expect FAIL (function missing).
- [ ] Step 3: Implement `macrostates` + `chapman_kolmogorov_error`; write `scripts/validate_v2.py`; run on all 28 bots.
- [ ] Step 4: Run tests — PASS.
- [ ] **Gate G3:** proceed to UI only if, for a majority of bots: CK error < 0.15 at chosen τ AND split-half macro ARI ≥ 0.6. Otherwise stop, write the negative result into `docs/analysis-v2-validation.md` + README, and do not build Task 5/6 datasets. Commit either way.

### Task 5: Cross-bot fingerprints

**Files:**
- Create: `scripts/generate_v2.py` (analysis half now, dataset half in Task 6)
- Test: `tests/test_microstates.py` (extend with alignment test)

**Interfaces:**
- Consumes: per-bot microstate kernels + macro assignments (Tasks 3–4), chosen τ and k from gates.
- Produces: `fingerprint(kernel, macros) -> dict` — macro stationary occupancy sorted descending, macro×macro transition matrix with rows/cols permuted to match that sort (label-switching documented in output), leading implied timescales; pairwise fingerprint distances printed in the validation doc with split-half distances as the noise floor on the same axes.

- [ ] Step 1: Write failing test — fingerprint invariant to permuting microstate labels (same kernel, relabelled states → identical fingerprint).
- [ ] Step 2: Run test — expect FAIL.
- [ ] Step 3: Implement `fingerprint` + permutation alignment; extend `generate_v2.py` analysis mode; run; append results to `docs/analysis-v2-validation.md`.
- [ ] Step 4: Run tests — PASS. Commit.

### Task 6: v2 datasets + UI integration

**Files:**
- Modify: `scripts/generate_v2.py` (dataset mode)
- Modify: `app.js` (load `data/v2.json` as third optgroup; default window = states of the largest macrostate)
- Test: existing pytest suite (schema check script in `generate_v2.py`: every dataset passes `validate_kernel`, row sums, run labels ⊆ state ids)

**Interfaces:**
- Consumes: Tasks 3–5 outputs. Produces: `data/v2.json` datasets in the existing schema — `states` = microstates (label `M1..Mk`, `community` = macrostate, positions: macro centres on a circle, microstates on small circles around their macro centre, same helper pattern as `generate_v0.py`), `kernel` = microstate kernel at τ, `run` = `labels[::τ]` (real per-frame sequence decimated to the analysis lag), `source` = Varley citation + parameters (τ, k, n_macro, feature mode, seed) per dataset. No `sampledWindows` needed: the single collective run feeds the existing JS sampled-trace path.

- [ ] Step 1: Extend `generate_v2.py` with `--datasets` mode + schema asserts; run it; inspect one dataset by hand (row sums, run length ≈ n_frames/τ).
- [ ] Step 2: Modify `app.js` init to fetch `data/v2.json` optionally (same pattern as v1) and add the third optgroup; set v2 default window to the largest macrostate's microstates.
- [ ] Step 3: Browser-verify (served locally): switch to a xenobot v2 dataset, play the walk (walker jumps neighbourhood-to-neighbourhood), toggle a whole macrostate off — Schur vs sampled must track within the Task 4 CK error scale; screenshot.
- [ ] Step 4: Full pytest + browser pass; commit.

### Task 7: Docs + ship

**Files:**
- Modify: `README.md` (v2 result — positive or negative — with the gate numbers), `RESEARCH.md` §10.

- [ ] Step 1: Write the v2 section honestly from gate outputs (including a negative G3 outcome verbatim if that is what happened).
- [ ] Step 2: Commit + push; verify remote HEAD; report gate numbers and the commit hash.

---

## Self-review notes (resolved during writing)

- Coverage: G1 lag diagnostic → Task 1; collective states → Tasks 2–4; Levin's neighbourhood question → Tasks 4–5; UI → Task 6; honest negative-result path → G3/Task 7. "Generate walk" from RESEARCH §7 v2 is deliberately deferred: it is trivial once a validated kernel exists and does not unblock the neighbourhood question.
- Type consistency: `transition_counts(bands, n_bands, lag)` is defined in Task 1 and reused by Task 3's `microstate_kernel`; dataset schema in Task 6 matches `app.js`'s existing consumers (`dataset.states[i].community`, `dataset.run`, `dataset.stationary`).
- Proportion: seven tasks, each with its own gate or test cycle; no task body is transcribed — implementers choose internals within the pinned interfaces.
