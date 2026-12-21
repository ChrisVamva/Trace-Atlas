# v5 Condition-Contrast Benchmark Implementation Plan (Pre-registered)

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Determine whether the frozen HMM temporal-state construction can recover a *known* condition contrast when recordings are long and labelled — converting v2–v4's ambiguous negatives ("construction unstable" vs "no signal / too little data") into a decisive benchmark verdict.

**Architecture:** A frozen audit first selects the primary corpus by pre-stated criteria (real labelled dataset if one qualifies; otherwise a synthetic benchmark with a pinned generator and a verified fallback). The v4 HMM construction is then applied *unchanged*. A secondary arm tests the same construction against per-bot behaviour labels in the existing Varley data. UI work happens only for a real-data primary pass.

**Tech Stack:** Python 3.13, numpy, hmmlearn ≥0.3,<0.4 (existing `requirements.txt`); BETSE pinned at commit `97b2b070e9b4ff8a6b4eecd484c81d3e80c369f7` if the synthetic arm uses it (fallback: numpy-only toy simulator below); existing Sigma.js frontend.

**Spec:** `RESEARCH.md` §9–§12; `docs/analysis-lag-sweep.md`, `docs/analysis-v2-validation.md`, `docs/analysis-v3.md`, `docs/analysis-v4.md`. Pre-registration freeze for v5 is this plan's Task 0 commit.

## Why this design (evidence)

- v1–v4 failures share two confounds never separated: (a) state constructions may be unstable, (b) Varley recordings are short (156–288 frames), single-condition, and possibly label-free by biology. No gate so far could distinguish "method broken" from "nothing to find".
- A labelled long-recording corpus removes both confounds: ground truth conditions exist by construction, and frame counts are set by us (1,000/recording vs ~270).
- Public-data audit during planning (Zenodo: no xenobot time-series datasets; Europe PMC: the candidate set below) found no ready-made long labelled Levin corpus. Hence the audit-first decision tree rather than betting on one source.
- The toy fallback generator was numerically verified *during planning* (pre-freeze): coupled vs coupling-blocked grids give mean pairwise correlation 0.84 vs 0.39–0.46 across seeds — a synchrony contrast of the kind gap-junction blockade produces in Levin-lab bioelectricity.

## Pre-registered selection rule (audited in Task 1, frozen here)

Audit candidates (complete list — no additions after Task 0):
1. Pai et al. (2026, *Science Advances*, PMC13885355) supplement — trained vs untrained synthetic constructs; check for per-bot time series (locomotion/physiology) in bulk downloadable form. Known: RNA-seq at GSE320387; behavioural data availability TBD by audit.
2. Varley et al. (2025) supplement (PMC12520083) — check whether raw calcium movies allow longer trace extraction than the shipped 156–288-frame series, and identify the exact per-bot behaviour metric (file/column in `results.zip` or supplement) for Arm V.
3. Zenodo / DataCite / Europe PMC searches with the queries recorded in the audit doc.

**Qualifying criteria (all required):** (a) bulk-downloadable time series, cells×frames or trajectories×frames extractable; (b) ≥2 conditions **or** per-recording behaviour/physiology labels; (c) ≥10 recordings per condition (or ≥20 labelled recordings); (d) licence permits reuse with attribution in a public non-commercial repo; (e) ≥500 frames/recording after extraction.
**Decision:** if any candidate qualifies → **Arm R** (real) is primary, corpus frozen in the audit doc *before* any gate computation on it. If none qualifies → **Arm S** (synthetic benchmark) is primary. Audit doc records pass/fail per criterion per candidate — selection by criteria, never by results.

## Pre-registered primary corpus — Arm S (only if Arm R unavailable)

- **Generator attempt order (frozen):** (1) BETSE at pinned commit `97b2b07…`, smoke-run one bundled circle-geometry config (`betse_test/data/v0.5.0/yaml/geo/circle`) to a cells×frames Vmem output. (2) If install/run fails after documented attempts, or the gap-junction coupling parameter cannot be isolated in its config, the **toy fallback triggers automatically** — no discretionary switching later.
- **BETSE arm (if smoke passes):** ~144-cell tissue, 1,000 recorded frames, 20 recordings/condition; condition = gap-junction conductance ×0.1 vs baseline, everything else identical; seeds/initialisations recorded in a generation manifest committed with the derived data. Exact config diff vs the bundled circle config is part of the manifest (BETSE's API is not frozen here because it cannot be known until the smoke run — the *contrast definition* above is frozen).
- **Toy fallback (equations frozen, verified during planning):** FitzHugh–Nagumo grid 12×12, von-Neumann periodic coupling; per cell `Icell ~ N(0.5, 0.35)`, `acell ~ N(0.7, 0.15)` (seeded per recording); `dV = V − V³/3 − W + Icell + D·Σ(Vn−V) + N(0, 0.05√dt)`, `dW = 0.08(V + acell − 0.8W)`, dt=0.1, 4,000 steps, record every 4 → 1,000 frames × 144 cells; **coupled D=0.15** (control) vs **blocked D=0.015** (condition); seeds 1000–1019 control, 2000–2019 blocked.
- **Scope label (mandatory everywhere):** synthetic-arm results benchmark *construction recovery under known ground truth*. Toy-arm results additionally carry "toy generator, not BETSE/biology" labelling. Neither arm licenses biological claims about xenobots.

## Frozen construction (identical to v4 — continuity is the point)

| Parameter | Frozen value |
|---|---|
| Features | 5 invariant features, unsmoothed, pooled standardisation (per corpus) |
| Model | `GaussianHMM(n_components=4, covariance_type="diag", n_iter=200, tol=1e-4, random_state=0, init_params="stmc", min_covar=1e-3)` (existing `HMM_CONFIG`) |
| Training | Pooled multi-sequence over the corpus recordings |
| Decoding/kernel | Viterbi per recording; lag-1 kernel; occupancy + kernel fingerprint; L1-sum distance (all existing v4 definitions) |
| Comparator (exploratory only) | v1 pooled band kernel at lag 10 — reported alongside, cannot overturn primary verdict |

## Gates (pre-registered thresholds)

- **G0 Generator contrast sanity (Arm S; Arm R equivalent = label-alignment check):** |mean pairwise correlation difference between conditions| ≥ **0.20** on per-cell z-scored traces (toy measured ≈0.4 coupled-vs-blocked during planning). Fail → benchmark invalid; fix generator or stop, never reinterpret.
- **G-A Stability ≥ 0.80:** half-1-pooled refit decoding agreement ARI on half-2 (v4 protocol exactly).
- **G-C Markovianity < 0.15:** pooled CK at τ=1; single τ=2 fallback as v4. Reported with the v4 weak-evidence caveat verbatim in spirit (sticky decoded kernels).
- **G-B Condition recovery (PRIMARY verdict gate):** leave-one-recording-out nearest-centroid classification on fingerprints (centroids from training folds only) accuracy ≥ **0.90**, **AND** median cross-condition fingerprint distance ≥ 2× median within-condition split-half distance. Both required.
- **Arm V (secondary, Varley behaviour):** Spearman ρ between fingerprint PCs/occupancy and the audit-frozen per-bot behaviour metric, |ρ| ≥ 0.5 with permutation p < 0.01 (10,000 permutations, seed 0), required to claim an association; reported regardless of Arm S/R outcome, labelled secondary.
- **Decision rule:** primary positive claim requires G0 + G-A + G-B (G-C reported). Any primary-gate fail → negative benchmark result documented; no parameter rescue within this plan.

## Global Constraints

- Pre-registration integrity: this table + selection rule committed (Task 0) before audit computations beyond metadata inspection, generator runs, or any gate. Audit may read metadata/supplement listings to apply criteria — it may not compute gate quantities on candidate corpora before selection is recorded.
- Anti-tuning: arm choice by frozen criteria only; k=3/5 HMM sensitivity, if run, is exploratory appendix only. Denominator = all recordings in corpus; errors count as failures.
- Data: raw third-party data stays gitignored (CC BY-NC where applicable); synthetic data generated by committed scripts is reproducible from seeds and may be committed as derived JSON only, labelled synthetic.
- Dependencies: numpy + hmmlearn (existing) for analysis; BETSE only in Task 2 smoke/generation attempt (its deps recorded in the manifest if used); toy fallback is numpy-only.
- TDD for new modules; full existing suite (92 tests) green at every boundary; seeds frozen (0; generator seeds per table above).
- Leakage disclosure carried forward: pooled standardisation/training includes halves used for fingerprints; G-A refit protocol bounds it; docs repeat disclosure.

## Review Focus

- Audit cherry-picking: criteria applied per candidate in a table; a candidate failing (e) on frames but beloved for other reasons still fails.
- BETSE config drift: manifest must show the *only* config change between conditions is the coupling parameter; any extra difference voids G0.
- Toy-arm circularity: toy synchrony contrast is built into features like `rss`/participation — G-B success on toy validates plumbing + recovery, explicitly not biological insight. Docs must say so.
- LORO classifier leakage: centroids from training folds only; fingerprint model itself is pooled-unsupervised (disclosed, as in all arms).
- Denominator games: 20/condition synthetic, or audit-frozen real counts — recorded before gates, errors counted.

## File Structure

- Create: `docs/analysis-v5-audit.md` (Task 1 record), `trace_atlas/synthetic.py` (toy generator; BETSE adapter only if smoke passes), `scripts/v5_analysis.py` → `docs/analysis-v5.md`, `scripts/generate_v5.py` → `data/v5.json` (conditional).
- Modify (conditional): `app.js` (optional v5 optgroup; real-data pass or clearly-labelled synthetic demo only).
- Test: `tests/test_synthetic.py`; extend `tests/test_hmm_states.py` only if interfaces change (they should not).
- Modify: `README.md`, `RESEARCH.md` §13, `requirements.txt` (only if BETSE arm used — its deps recorded in manifest instead; analysis env unchanged).

---

### Task 0: Freeze pre-registration

- [ ] Step 1: Commit this plan + README roadmap link before audit computations, generator runs, or gate analysis. Hash = pre-registration timestamp.

### Task 1: Audit + Arm V metric freeze

**Files:** Create `docs/analysis-v5-audit.md`.

- [ ] Step 1: For each frozen candidate: record source, licence, bulk time-series availability with exact URLs/files inspected, condition/label structure, recording/frame counts; apply criteria (a)–(e) in a table.
- [ ] Step 2: Identify Varley per-bot behaviour metric (exact file + column + units) from the supplement; freeze it in the audit doc. If none exists, record Arm V as not executable with evidence.
- [ ] Step 3: Record arm decision (R with exact corpus, or S) with criterion evidence. Commit. **No gate quantities computed in this task.**

### Task 2: Corpus generation (Arm S) or ingestion (Arm R) + G0

**Files:** Create `trace_atlas/synthetic.py` (toy, regardless — it is the fallback and the G0 testbed), `scripts/v5_analysis.py` (corpus loading + G0 section).

**Interfaces:** `generate_toy_corpus() -> list[Recording]` with frozen equations/seeds above, each recording `{traces (cells×frames), condition}`; Arm R adapter (if selected) producing the same shape from the audit-frozen source; `condition_contrast(records) -> float` (|Δ mean pairwise corr|).

- [ ] Step 1: BETSE smoke (Arm S only): install pinned BETSE, run bundled circle config short; document success/failure with commands. On success, build BETSE corpus per frozen contrast and commit manifest; on failure, toy corpus per frozen equations. (Arm R: ingestion adapter + label alignment record instead.)
- [ ] Step 2: G0 check on the corpus (≥0.20 synchrony contrast for Arm S). Fail → stop: record in `docs/analysis-v5.md`, go to Task 5. Commit either way.

### Task 3: Frozen HMM construction + Gates G-A/G-C (primary corpus)

**Files:** Extend `scripts/v4_analysis.py` reuse — primarily `scripts/v5_analysis.py`; `docs/analysis-v5.md`.

- [ ] Step 1: Apply v4 frozen pipeline unchanged (features → pooled standardisation → HMM → Viterbi → lag-1 kernels) to the primary corpus.
- [ ] Step 2: G-A (half-refit ARI ≥ 0.80) and G-C (CK τ=1 < 0.15, τ=2 fallback once) exactly as v4; record monitor/occupancy/gate numbers. Commit.

### Task 4: Condition recovery (G-B) + Arm V behaviour test

**Files:** Extend `scripts/v5_analysis.py`; append to `docs/analysis-v5.md`.

- [ ] Step 1: Fingerprints per frozen definition; LORO nearest-centroid accuracy (fold-only centroids) and cross- vs within-condition split-half distances → G-B verdict (≥0.90 AND ≥2×).
- [ ] Step 2: Arm V (if metric frozen in Task 1): v4-style HMM fingerprints on Varley recordings vs behaviour metric — Spearman ρ + permutation p (10k, seed 0), labelled secondary. Exploratory comparator (band kernel lag 10) reported alongside, labelled exploratory.
- [ ] **Gate check:** primary positive requires G0+G-A+G-B. UI (next task) only on real-data primary pass, or synthetic pass with explicit SYNTHETIC labelling. Commit either way.

### Task 5: Conditional datasets/UI (only if gates pass)

**Files:** Create `scripts/generate_v5.py` → `data/v5.json`; Modify `app.js` (optional optgroup); real-Arm UI labels show condition per recording in dataset label.

- [ ] Step 1: Generate + schema asserts (28→corpus-size datasets, row sums, run labels ⊆ states); synthetic datasets carry `synthetic: true` in source and label text.
- [ ] Step 2: Wire frontend; browser-verify one recording per condition (state dwell differs visibly / window toggle sane). Commit.

### Task 6: Docs + ship

**Files:** Modify `README.md`, `RESEARCH.md` §13.

- [ ] Step 1: State outcome with exact gate numbers, arm actually executed and why (audit citation), pre-registration hash, scope labels (synthetic/toy caveats verbatim where applicable, G-C weak-evidence caveat, G-B honest-null note for Arm V).
- [ ] Step 2: Commit + push at handoff (controller confirms); verify remote HEAD; report.

---

## Self-review notes (resolved during writing)

- Coverage: the two confounds (no labels, too-short data) map to the audit/benchmark design; the one construction dimension not yet isolated (temporal decoding under known ground truth) gets a decisive test; Arm V extracts the remaining signal in existing data without new collection.
- Pre-registration audit: selection rule, corpus sizes, generator equations/seeds, thresholds, and fallback order are all frozen above; the only knowable-later item (BETSE config mechanics) is fenced by a manifest requirement and an automatic fallback trigger.
- Proportion: 6 tasks; analysis reuses v4 code paths verbatim, so the novel work is corpus+audit+classification — an appropriate size for the question.
