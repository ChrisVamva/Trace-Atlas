# v3 Shared Codebook Implementation Plan (Pre-registered)

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Test whether collective neighbourhoods of xenobot calcium activity are reproducible when microstate definitions are learned once from all 7,614 pooled frames (shared codebook) instead of re-estimated per bot from ~270 frames — under parameters frozen in this document before any v3 analysis is run.

**Architecture:** Pool the five invariant per-frame features (smoothed) from all 28 bots; fit one seeded k-means codebook (k=6) and one spectral macrostate partition (3 macrostates) of the pooled lag-5 kernel; then measure per-bot fingerprints in that shared state space. Stability is judged by three pre-registered gates (codebook ARI, pooled CK, fingerprint split-half vs cross-bot distance). UI/datasets (Task 4) are built only if all gates pass.

**Tech Stack:** Python 3.13 + numpy only; existing `trace_atlas/` modules; existing Sigma.js frontend (unchanged schema).

**Spec:** `RESEARCH.md` §9–§10 (v1/v2 outcomes), `docs/analysis-lag-sweep.md` (Gate G1), `docs/analysis-v2-validation.md` (Gate G3). This plan supersedes the v2 plan's Tasks 5–6, which were dropped after G3.

## Why v2 was unstable (evidence this plan answers)

- Per-bot microstates were re-fit from 156–288 frames each: split-half macro ARI median 0.06, micro CK median 0.43 (0/28 bots < 0.15). State definitions themselves were the noise.
- Single-frame invariant features are noisy estimates; unsmoothed frame labels flicker.
- Per-bot label spaces are unaligned (permutation), so cross-bot comparison (v2 Task 5, never built) would have compared arbitrarily relabelled states.
- Effective pooled data is 7,614 frames / 4,120 cells across 28 bots — ~30× a single bot — but v2 never pooled.

## Pre-registered parameters (FROZEN — committed before any v3 code or analysis runs)

| Parameter | Frozen value | Rationale recorded *before* seeing v3 outcomes |
|---|---|---|
| Features | v2 five invariant features (`mean_signal`, `active_fraction` z>1, `rss`, `participation_ratio`, `std_signal`) | Only bot-invariant set available (v2 Task 2); no new feature fishing |
| Smoothing | Centred rolling mean, window **5 frames**, per feature, edges shrink window | v2 labels flickered frame-to-frame; w=5 damps single-frame noise. Declared here, not tuned |
| Standardisation | Pooled mean/std over **all** smoothed frames of all 28 bots | Shared codebook requires one space; disclosed (see Gates) |
| Codebook | k-means **k=6**, seed **0**, n_init **8**, on pooled frames (7,614 minus smoothing edges) | k=6 ≈ 1,200 frames/cluster pooled; v2's per-bot k=4 on ~270 frames was the failure mode |
| Lag τ | **5 frames** primary | v1 diagnostic: cross-bot distance peaked τ=5–10; smallest in window = most transitions retained |
| Lag fallback | τ=**10** for Gate G-C only, evaluated once if τ=5 fails G-C | Declared now (was in the same pre-existing peak window); no other τ may be tried |
| Macrostates | **3**, spectral lumping of pooled kernel (existing `macrostates()`), seed 0 | Fewer, larger macrostates than v2's 2-on-4-microstates; pooled kernel is well estimated |
| Kernel estimation | Lag-τ transitions counted **within** each bot only, summed over bots for pooled kernel; no cross-bot transitions | Recordings are independent; concatenation would fabricate transitions |
| Fingerprint (per bot) | Macro occupancy (3-vector) + macro transition matrix (3×3, lumped with pooled stationary weights), in shared labels | Alignment-free by construction (one labelling for all bots) |
| Fingerprint distance | d = L1(occupancy diff) + L1(macro-kernel diff) | Simple, pre-declared; no metric shopping |
| Seeds | **0** everywhere (`default_rng(0)`) | Reproducibility; matches v2 |

**Anti-tuning commitments:** (1) No parameter above changes after Task 0 commit, regardless of gate outcomes. (2) k=4, k=8 and unsmoothed features may be reported in a clearly-labelled *exploratory sensitivity appendix* — they cannot overturn the primary verdict. (3) All 28 bots enter every gate; pipeline errors count as failures with denominator 28 (v2 lesson). (4) No bot exclusion, no threshold edits.

## Gates (pre-registered thresholds — same spirit as v2, applied to pooled quantities)

- **G-A Codebook stability ≥ 0.80:** split each bot's frames temporally in halves; pool half-1 frames → codebook B; assign half-2 frames by B and by the full codebook A; ARI(A, B assignments on half-2) ≥ 0.80 required. (Large-N check; expected to pass — if it fails, the construction itself is invalid.)
- **G-C Markovianity < 0.15:** pooled microstate CK error ‖P(5)² − P(10)‖∞ < 0.15. One pre-declared τ=10 fallback (above) if this fails.
- **G-B Fingerprint reproducibility:** median within-bot split-half fingerprint distance (halves = temporal frame halves, codebook fixed) < 0.5 × median cross-bot pairwise fingerprint distance. This is the v2 G1 criterion (2×) on the new metric, and the primary scientific gate: it asks whether bots differ beyond their own sampling noise. Note the honest null: all 28 recordings are the same preparation with no condition labels — a G-B failure may mean *there is no bot-level signal to find*, which is a result, not a method failure.
- **Decision rule:** all of G-A, G-C, G-B pass → Task 4 (datasets/UI). Any fail → stop, Task 5 documents the negative result. No fourth attempt within this plan.

## Global Constraints

- Pre-registration integrity: this file's parameter table is committed (Task 0) before v3 code exists; later edits to parameters invalidate the run and must be labelled exploratory.
- Raw data stays in gitignored `data/raw/` (CC BY-NC); only derived aggregates committed, with attribution. Fetch via existing `scripts/fetch_calcium.py` only.
- numpy only. TDD for every new function (failing test first). Seeds frozen at 0.
- Existing v0/v1/v2 code paths stay regression-green; the 57-test suite must pass at every task boundary.
- Shared-codebook leakage disclosed wherever used: standardisation and codebook fit on all frames (including halves used for G-B fingerprints). G-A exists precisely to bound this: it refits on half-1 only.
- Every quantitative claim ships with its split-half/cross-bot baseline in the same table.

## Review Focus

- Smoothing implemented on the full recording before any half-split leaks future frames into past ones (centred window) — acceptable for descriptive states, but G-A/G-B splits must be by bot-temporal-halves of the *smoothed* series consistently; centres crossing the split boundary are disclosed, not hidden.
- Pooled standardisation dominated by high-cell-count bots (frames weight ∝ recording length, roughly equal per bot — acceptable; cells don't enter frame counts).
- Macrostates from pooled kernel: a macro with zero pooled stationary mass → gate failure recorded, bot set unchanged (denominator stays 28).
- K-means on 7,614×5 pooled frames: empty-cluster guard from v2 (`k > n//10` uses pooled n — must not be applied per bot).
- Fingerprint distance mixing occupancy + kernel L1 scales: pre-registered sum, no reweighting after seeing G-B.

## File Structure

- Modify: `trace_atlas/collective.py` — add `smoothed_features(traces, window=5)`.
- Modify: `trace_atlas/microstates.py` — promote `lump_kernel` from `scripts/validate_v2.py` into the module (single implementation); add codebook helpers.
- Create: `scripts/v3_analysis.py` — pooled codebook, gates G-A/G-C/G-B → `docs/analysis-v3.md` (generated record).
- Create (conditional): `scripts/generate_v3.py` → `data/v3.json` in the existing dataset schema (states identical across bots: same labels, positions, communities).
- Modify (conditional): `app.js` — load `data/v3.json` as a fourth optgroup only. No other frontend change.
- Test: extend `tests/test_collective.py`, `tests/test_microstates.py`.
- Modify: `README.md`, `RESEARCH.md` §11.

---

### Task 0: Freeze pre-registration

**Files:** this plan file (already written).

- [ ] Step 1: Commit this plan + README roadmap link **before** writing any v3 code or running any v3 analysis. The commit hash is the pre-registration timestamp. (Controller applies the anti-tuning commitments from this point.)

### Task 1: Smoothed features + shared codebook primitives

**Files:**
- Modify: `trace_atlas/collective.py`, `trace_atlas/microstates.py`
- Test: `tests/test_collective.py`, `tests/test_microstates.py` (extend)

**Interfaces:**
- Consumes: `frame_features(traces)` (v2 Task 2); `standardise`, `kmeans_labels` (v2 Task 3).
- Produces: `smoothed_features(traces, window=5) -> dict[str, np.ndarray]` (centred rolling mean per v2 feature, edge-shrunk; `window` must be odd positive int, else `ValueError`); `fit_codebook(X, k=6, seed=0, n_init=8) -> dict` with keys `centroids`, `mean`, `sd` (standardisation fit inside); `assign_codebook(X, codebook) -> np.ndarray` (standardise with stored mean/sd, nearest centroid); `lump_kernel(kernel, macros, stationary) -> np.ndarray` promoted from `scripts/validate_v2.py` (script updated to import it — one implementation only).

- [ ] Step 1: Write failing tests — smoothing on a hand-checked 1-feature series (via 2-cell traces): window=5 centred values at edges/interior computed by hand; even window raises; codebook assign recovers obvious clusters; `fit_codebook` twice same seed → identical centroids; lump of identity macros = kernel.
- [ ] Step 2: Run `pytest tests/test_collective.py tests/test_microstates.py -q` — expect FAIL (missing functions).
- [ ] Step 3: Implement the four functions; migrate `validate_v2.py` to imported `lump_kernel` (behaviour identical: regenerate `docs/analysis-v2-validation.md`, diff must be empty).
- [ ] Step 4: Run full suite — PASS (57 prior + new). Commit.

### Task 2: Pooled codebook + Gates G-A and G-C

**Files:**
- Create: `scripts/v3_analysis.py`
- Produces: `docs/analysis-v3.md` record (pooled frame count, codebook sizes, pooled kernel, macrostates, G-A ARI, G-C CK at τ=5 and, only if needed, τ=10)

**Interfaces:**
- Consumes: Tasks 1 primitives; raw series from `data/raw/`; `macrostates(P, 3)`, `chapman_kolmogorov_error` (v2 Task 4).
- Produces: shared codebook + macro assignment saved by the script to `docs/analysis-v3.md` and reused by Task 3 via importable functions in the script (no pickle artefacts).

- [ ] Step 1: Write `scripts/v3_analysis.py` implementing: pooled smoothed features → standardise (pooled) → k-means k=6 seed 0 → per-bot lag-5 label sequences → pooled counts/kernel → `macrostates(P_pool, 3)` → G-A (half-1 pooled codebook B vs full A on half-2 frames, ARI via existing `adjusted_rand_index`) → G-C (pooled CK at τ=5; τ=10 once if failed).
- [ ] Step 2: Run it; record G-A/G-C numbers in `docs/analysis-v3.md` and the report.
- [ ] **Gate check:** if G-A < 0.80 or G-C fails at both τ → stop: Task 3+ cancelled, go to Task 5 with the failure recorded. Commit either way.

### Task 3: Per-bot fingerprints + Gate G-B

**Files:**
- Modify: `scripts/v3_analysis.py` (append fingerprint section)
- Produces: per-bot macro occupancy + macro kernel, split-half distances, cross-bot distance distribution, G-B verdict in `docs/analysis-v3.md`.

- [ ] Step 1: Implement fingerprint per frozen definition (shared labels; lump with pooled stationary weights via Task 1 `lump_kernel`).
- [ ] Step 2: Compute within-bot split-half distances (temporal halves, fixed codebook) and all pairwise cross-bot distances; evaluate G-B (median within < 0.5 × median cross).
- [ ] Step 3: Exploratory appendix (labelled, cannot overturn verdict): k=4 and k=8 codebooks → same G-B metric; unsmoothed features at k=6. One table, clearly marked exploratory.
- [ ] **Gate check:** G-B pass required for Task 4. Fail → Task 5 negative path. Commit either way.

### Task 4: v3 datasets + UI (ONLY if G-A + G-C + G-B all pass)

**Files:**
- Create: `scripts/generate_v3.py` → `data/v3.json`
- Modify: `app.js` (optional v3 fetch + optgroup, same pattern as v1)

**Interfaces:** Existing dataset schema; `states` identical across bots (M1..M6 labels, macro communities, macro-centre positions like v0 synthetic); `kernel` = per-bot microstate kernel at τ=5; `run` = decimated label sequence (`labels[::5]`); `source` carries frozen parameters (k, τ, seed, smoothing, codebook fit scope) + Varley citation/CC BY-NC.

- [ ] Step 1: Generate + schema-assert (row sums, run labels ⊆ states, 28 datasets).
- [ ] Step 2: Wire `app.js`; browser-verify one bot (walk jumps between macrostates; window toggle at macro level tracks sampled vs Schur).
- [ ] Step 3: Full pytest + browser pass. Commit.

### Task 5: Docs + ship (positive or negative)

**Files:** Modify `README.md`, `RESEARCH.md` §11.

- [ ] Step 1: State the outcome with exact gate numbers (pass: fingerprint distinguishability result; fail: which gate, by how much, and the honest-null caveat). Link analysis docs; keep exploratory appendix labelled.
- [ ] Step 2: Commit + push (per project pattern); verify remote HEAD; report.

---

## Self-review notes (resolved during writing)

- Coverage: stability root causes (per-bot refits, flicker, label permutation) each map to a frozen design element (shared codebook, smoothing, shared labels/fingerprints). The honest-null possibility (same-preparation bots may simply not differ) is a pre-registered outcome, not a failure to hide.
- No post-hoc freedom remains in primary parameters; the only declared fallback (τ=10 for G-C) and exploratory appendix are fenced off from the verdict.
- Type consistency: `fit_codebook`/`assign_codebook` are the only new cross-task interfaces; Task 4 consumes Task 2's macro assignment via the analysis script's functions, pinned above.
- Proportion: 5 tasks + freeze; the conditional Task 4 is one dataset-generation step because the schema/UI already exist. No code bodies transcribed beyond pinned signatures.
