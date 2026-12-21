# Trace Atlas — build research

Independent Orange Tomato prototype. Not Hoffman's tool, not Levin-lab software,
and not endorsed by either. Researched 2026-12-21.

Question researched: Hoffman, in the Trace Institute podcast
"Donald Hoffman's Math Meets Michael Levin's Biology" (2025/26, ~1:24):
"We haven't done it… we don't have a professional level tool to visualize this."
Levin proposed sending a data file — "Xenobot calcium signaling over three
hours or the motion of cells or the bioelectric states" — to be treated as
"navigation through your structure," and asked where the walk ends up and
which neighbourhood it lands in. Hoffman proposed fitting "the simplest
hierarchical trace logic model" to such data. This document establishes what
is publicly specified, what data exists, and how to build that visualiser.

## 1. The maths we can implement exactly (published, open)

Source: Hoffman, Prakash & Chattopadhyay, *Traces of Consciousness* (2025
preprint, CC BY 4.0 per the manuscript), traceinstitute.org.

- An observer is a finite Markov kernel `P` (row-stochastic matrix) over its
  states. For a subset `A` of states (an "observer window"), partition `P`
  into blocks `a` (A→A), `b` (A→A′), `c` (A′→A′), `d` (A′→A). The trace
  chain on `A` — what an observer restricted to `A` actually sees, including
  excursions into hidden states — is, eq. 12 of the paper:

      p_A = a + b (Σ_{k≥0} c^k) d = a + b (I − c)^{-1} d

  This is the Schur-complement / first-return formula (known in mathematics
  for over a century; the paper's contribution is the trace-logic reading).
- Worked examples in the paper give us free unit tests:
  - `Q_rgb` = [[.2,.3,.5],[.5,.1,.4],[.4,.5,.1]] traced to {red,green}:
    row 1 [[.4222,.5778]] agrees with eq. 12. The paper prints row 2 as
    [[.7071,.2929]], which does **not** follow from its own eq. 8 + eq. 12
    (correct Schur value: [[.6778,.3222]]; verified by glyph-level PDF
    extraction and by direct simulation reasoning). Draft-preprint
    arithmetic slip — Trace Atlas asserts the verified value and flags
    the discrepancy in `tests/test_kernel.py`.
  - `Q` = [[.3,.2,.5],[.5,.3,.2],[.3,.3,.4]] traced to {1,2} must give
    [[.55,.45],[.6,.4]].
- Finite sampling (paper §3): the trace is an infinite-sample ideal. From a
  finite run you delete hidden states and count transitions ("sampled trace
  chain"); the paper shows short windows produce artefacts dominated by 0s
  and 1s that do not resemble the true trace. **Design consequence:** Trace
  Atlas must show uncertainty (bootstrap intervals) and must display the
  empirical sampled trace next to the theoretical `p_A`, not just one of them.
- Stationary measure: if `P` is ergodic, the trace's stationary measure is
  the normalised restriction of `P`'s — a cheap correctness check.
- Recursion (Trace Whitepaper, 2026, traceinstitute.org): a *Policy Level*
  is a Markov kernel over observer windows (state-space changes); a
  *Meta-policy Level* is a Markov kernel over policies; and so on. The
  whitepaper does **not** contain the "duration-resolved" variant Hoffman
  names in the podcast — that definition is not public as of this research.
  **Design consequence:** v1 implements the published level-0 trace exactly
  and implements policy/meta-policy levels as our own labelled extension.
  Anything calling itself "duration-resolved RTL" would be invention.

## 2. The data actually exists (public proxy for Levin's offer)

Varley, Pai, Grasso, Lunshof, Levin & Bongard, "Identification of brain-like
complex information architectures in embryonic tissue of *Xenopus laevis*
organoids", *Communicative & Integrative Biology* (2025),
DOI 10.1080/19420889.2025.2568307, PMC12520083. Licence: **CC BY-NC**.

Verified by download inspection (Europe PMC supplementaryFiles endpoint):

- Supplement `KCIB_A_2568307_SM1148.zip` contains `calcium_data.tar.gz`:
  **28 basal-xenobot Ca²⁺ series**, `xenobot_series_01.npz … _32.npz`
  (non-contiguous numbering), each a single float64 matrix, mean ≈ 0
  (z-scored), shapes ranging (28…293) × (156…288) — rows are cells,
  columns are frames (to be re-confirmed against the paper's extraction
  pipeline at build time; the paper describes per-cell traces extracted
  from videos, N=28 bots recorded 1–2 h).
- `results.zip`: the paper's own result tables (autocorrelation, Φ,
  modularity, mutual-information, etc.) — usable as sanity benchmarks.
- CC BY-NC means: attribution required, non-commercial reuse. **Do not
  commit the raw data to the repo by default**; ship a fetch script that
  pulls from Europe PMC, keep derived matrices (transition counts) under
  citation. BETSE-generated synthetic bioelectric series (Levin lab's
  open-source BSD-licensed simulator, github.com/betsee/betse) are the
  licence-clean labelled testbed: known perturbations = ground truth.

## 3. The hard scientific choice: what is a "state"?

Hoffman's podcast example discretises into bands ("three kinds of voltage
bands"). The mature analogue literature is Markov State Models (MSMs) from
molecular dynamics — trajectory → microstates → transition matrix →
macrostates ("neighbourhoods") — implemented in deeptime (successor to
PyEMMA; Hoffmann et al. 2021). Two candidate state constructions:

- **A. Per-cell band states (pooled).** Each cell's z-scored trace → 3 bands
  (low/mid/high); pool transitions over cells. Robust with ≤288 frames,
  matches Levin's example literally, but discards collective synchrony.
- **B. Collective microstates (MSM-style).** Frame vector (all cells) →
  PCA/TICA reduction → cluster frames into k microstates → transition
  matrix over microstates → lump into macrostates by spectral/PCCA+
  clustering on eigenvectors of `P`. Preserves collective patterns and
  directly answers "which neighbourhood does the walk end up in?", but
  per-bot series are short (≤288 frames) so estimates are thin.

Recommendation: pipeline supports both, **A is the default view, B is the
exploratory view**, and the UI exposes lag time τ and band/k choices with a
Chapman–Kolmogorov / implied-timescales check (deeptime implements both)
instead of hiding a single chosen discretisation. Cross-bot comparison
uses per-bot models + summary statistics, since cell identities differ
between bots and cannot be pooled raw.

## 4. Visualisation: libraries researched

- **Sigma.js v4 + graphology** (MIT): WebGL renderer, "hundreds of
  thousands of nodes and edges"; graphology standard library includes
  Louvain communities and ForceAtlas2 layout. Best for the atlas map.
- **Cytoscape.js** (MIT): compound (nested) nodes natively — communities
  containing states containing substates — plus fCoSE layout; Canvas-based,
  weaker at very large scale. Best if nested hierarchy must be structural
  rather than coloured.
- **Python analysis side:** numpy/scipy for kernels and the Schur trace
  (matrices here are tiny: ≤ a few hundred states; inversion is trivial);
  igraph + leidenalg for Leiden communities; deeptime optional for
  TICA/MSM/PCCA+ and CK tests.

Recommendation: **Python computes, browser renders.** A Python step turns
a series into kernels, traces, communities and walk JSON; a static
Vite + Sigma.js frontend renders it (deployable to GitHub Pages, no
server). Cytoscape.js is the fallback if compound nesting wins in the spike.

## 5. Views (what Hoffman/Levin actually asked to see)

1. **Atlas map** — nodes = states, sized by stationary probability; edges =
   transitions, width = flow; colour = community/macrostates (communities
   precomputed, since layout must be stable between frames).
2. **Walk playback** — time scrubber over the real recording; walker moves
   node-to-node with a fading trail; current neighbourhood labelled; small
   cells×time heatmap strip synchronised below.
3. **Observer window (signature view)** — toggle any subset `A`; live
   recompute of `p_A = a + b(I−c)^{-1}d`; side-by-side: raw restricted
   block `a` vs true trace `p_A` vs empirical sampled trace (delete hidden
   states from the actual run). This three-way discrepancy *is* the
   finite-sampling lesson of the paper, made visible. Excursions into
   hidden states can be replayed as ghost path segments.
4. **Matrix heatmap** — transition matrix reordered by community, for
   figure export.
5. **Generate walk (phase 2)** — sample a fresh trajectory from fitted `P`
   or `p_A`: Hoffman's reverse experiment (model data back to biology) in
   one button, once the kernel exists sampling is trivial.
6. **Policy level (phase 3, labelled extension)** — windows as nodes,
   Markov transitions between windows under perturbation, per the
   whitepaper's Policy/Meta-policy levels.

## 6. Validation gates (non-optional)

- Unit tests: both paper worked examples (§1) reproduce exactly.
- Row sums = 1 for every kernel/trace; stationary-restriction identity.
- Markov-property evidence: CK test + implied timescales across τ;
  displayed, not asserted.
- Bootstrap confidence intervals over frames/cells on every reported
  probability (finite-sampling section of the paper demands this).
- Sensitivity sweep (bands / k / τ) visible in UI; results that flip under
  reasonable settings are reported as unstable.
- Sanity vs the source paper's own `results.zip` tables (modularity etc.).
- Labelled control: BETSE synthetic series with known perturbation must be
  classified correctly by neighbourhood before any biological claim.

## 7. Build sequence

- **v0 (spike, synthetic):** paper's RGB example only — trace formula,
  window toggle, three-way matrix comparison. No biological data, no
  licence issues; proves the maths and the Sigma skeleton.
- **v1:** one xenobot Ca²⁺ series (per-cell bands, mode A) end-to-end:
  atlas map + walk playback + observer window.
- **v2:** collective microstates (mode B), all 28 bots, cross-bot summary;
  "generate walk" button.
- **v3:** policy-level view (labelled as our extension, not Hoffman's
  unpublished duration-resolved version).

## 8. Risks and open questions

- Duration-resolved RTL is not public; v1 must not claim it.
- Series are short (≤288 frames): many transitions will be poorly
  estimated; CIs and the sampled-vs-theoretical view are the mitigation.
- CC BY-NC on the xenobot data: fetch script, not vendored data; check
  Orange Tomato use-case against the NC clause before publishing figures.
- `.npz` orientation (cells×frames vs frames×cells) to confirm in v1 loader.
- No healthy/cancer-style ground-truth labels in the Ca²⁺ set; the
  classifier test Levin sketched ("cells 1, 3, 7 in one neighbourhood…")
  needs the BETSE labelled testbed or a labelled published dataset.

## Sources

- Hoffman, Prakash & Chattopadhyay (2025), *Traces of Consciousness* —
  traceinstitute.org/papers/foundational/2025-hoffman-et-al-traces-of-consciousness.pdf
- Trace Institute (2026), *Trace Whitepaper* — traceinstitute.org/papers/Trace-Whitepaper.pdf (policy/meta-policy levels; no "duration-resolved")
- Varley et al. (2025), *Communicative & Integrative Biology*,
  DOI 10.1080/19420889.2025.2568307, PMC12520083 — Ca²⁺ supplement via
  Europe PMC `supplementaryFiles` endpoint (inspected 2026-12-21)
- Sigma.js v4 / graphology — sigmajs.org, graphology.github.io (MIT)
- Cytoscape.js — js.cytoscape.org (MIT)
- deeptime — deeptime-ml.github.io; Hoffmann et al. 2021,
  doi:10.1088/2632-2153/ac3de0
- BETSE/BETSEE — github.com/betsee/betse (BSD 2-clause)
- Trace Institute podcast, "Donald Hoffman's Math Meets Michael Levin's
  Biology" — youtube.com/watch?v=l2nxn02A5KE (~1:24 passage)

## 9. v1 status (built)

- Pipeline: `scripts/fetch_calcium.py` (Europe PMC → `data/raw/`,
  gitignored) → `trace_atlas/calcium.py` (per-cell tertile bands,
  pooled lag-1 kernel, per-window delete-hidden pooled counts) →
  `scripts/generate_v1.py` → `data/v1.json` (derived aggregates only,
  CC BY-NC attribution in every dataset description).
- Orientation verified numerically: rows are cells (each exactly
  z-scored), columns are frames.
- Validation on real data: across all 28 bots × 3 two-band windows,
  empirical delete-hidden pooled sampled trace vs theoretical Schur
  trace — max entry difference 0.0099, median 0.0028. Full-window
  identity is exact (0.000) in the UI.
- Limitation found: pooled lag-1 band kernels are sticky
  (diagonal 0.79–0.92) and near-identical across bots — dominated by
  frame-to-frame autocorrelation. The neighbourhood/classifier
  question needs v2 collective microstates and/or larger lag times.

## 10. v2 status (negative result: Gates G1 and G3 fail)

Plan: `docs/superpowers/plans/2026-12-21-v2-neighbourhoods.md`.
Tasks 1–4 were executed; Tasks 5–6 (v2 datasets/UI) were skipped per
plan because Gate G3 failed. All numbers below are taken verbatim from
the two analysis documents; no threshold was tuned after seeing results.

### What was built

- Task 1 — lag diagnostic (`docs/analysis-lag-sweep.md`): per bot,
  pooled tertile-band kernels at τ = 1, 2, 5, 10, 20, 40; cross-bot vs
  within-bot split-half L1 distances.
- Task 2 — invariant collective per-frame features (`frame_features`).
- Task 3 — microstates: standardised invariant features → seeded
  k-means (k = 4, seed 0) → lagged microstate kernel at τ.
- Task 4 — macrostates + validation (`docs/analysis-v2-validation.md`):
  spectral lumping of P(τ) into 2 macrostates, Chapman–Kolmogorov error
  at micro and macro level, split-half macrostate ARI.

Parameters fixed before the Task 4 run: invariant features (Gate G2
decision), k = 4, seed 0, τ = 5 (smallest lag in the plan diagnostic's
peak cross-bot window, 5–10, avoiding lag-1 autocorrelation dominance
while 2τ = 10 stays estimable on the shortest recording — 156 frames).

### Gate G1 — fail at every lag

Criterion: median cross-bot distance ≥ 2× median split-half distance.

| τ | mean diagonal | cross-bot median | split-half median | ratio |
|---|---|---|---|---|
| 1 | 0.8682 | 0.0867 | 0.0690 | 1.26 |
| 2 | 0.7402 | 0.1601 | 0.1342 | 1.19 |
| 5 | 0.5472 | 0.2426 | 0.2554 | 0.95 |
| 10 | 0.4557 | 0.2399 | 0.3191 | 0.75 |
| 20 | 0.3957 | 0.2226 | 0.3527 | 0.63 |
| 40 | 0.3566 | 0.2152 | 0.3706 | 0.58 |

No τ meets the criterion: mode-A fingerprints at these lags are
indistinguishable from within-bot noise. Per plan this made collective
mode (Task 2 onward) mandatory rather than optional.

### Gate G3 — fail (2/28, majority ≥ 15 required)

Criterion at τ = 5: majority (≥ 15 of 28) of bots with macro
(coarse-grained) CK < 0.15 **and** split-half macro ARI ≥ 0.6.

- Both criteria: **2/28** (majority ≥ 15 required) — FAIL.
- Macro CK < 0.15: 11/28, median 0.1412.
- Split-half macro ARI ≥ 0.6: 2/28, median 0.0595.
- Micro CK < 0.15: 0/28, median 0.4271 (context; the gate uses macro).
- 7 bots errored on transient states — a microstate with no outgoing
  lag-5 pairs, or a macrostate of zero stationary mass — and are
  counted as failures. Among the 21 computed bots the tally is 2/21,
  so excluding errors does not change the verdict.

Reading: the macro CK criterion alone is borderline-passable for a
minority (11/28, median just under threshold), but the macrostates do
not reproduce across split halves of the same recording (median ARI
0.0595, essentially chance), so the "neighbourhoods" are not stable
objects on this data. Per plan: stop, publish the negative result,
do not build Tasks 5–6.

### What would need to change

- A stabler state construction: split-half ARI near 0 means the
  feature/clustering pipeline, not the CK test, is the binding failure.
- More frames per bot: 156–288 frames is thin for estimating a 4-state
  kernel at τ = 5 and checking it at 2τ = 10.
- Different features: the invariant collective set (Gate G2 choice) is
  the only feature mode validated at G3; alternatives would be a new
  pre-registered run, not a post-hoc substitution.
- A longer or differently-sampled recording would also revisit G1,
  where no lag separated bots from within-bot noise at these lengths.

## 11. v3 status (negative result: Gates G-A and G-C fail)

Plan: `docs/superpowers/plans/2026-12-21-v3-shared-codebook.md`,
pre-registered — its parameter table was committed at `b935717`
(Task 0) before any v3 code or analysis existed, and the gates were
not changed afterwards. Numbers below are taken verbatim from
`docs/analysis-v3.md` (Task 2); no parameter was tuned to pass.

### What was built

- Task 1 — smoothed invariant collective features (centred smoothing,
  window = 5, edge-shrunk, per bot on the full recording), a shared
  codebook (`fit_codebook`/`assign_codebook`: pooled standardisation
  over all smoothed frames, k-means k = 6, seed 0, n_init = 8), and a
  promoted `lump_kernel`.
- Task 2 — pooled codebook + Gates G-A and G-C
  (`docs/analysis-v3.md`): 28/28 bots, 7,614 pooled frames (denominator
  pinned at 28; no bot-level errors occurred, denominator stayed
  28/28). Pooled lag-5 transitions counted within each
  bot only and summed over bots; macrostates from `macrostates(P_pool, 3)`,
  seed 0.
- Tasks 3–4 were cancelled per the plan's decision rule (any Task 2
  gate failure → stop). Task 3 (per-bot fingerprints, Gate G-B) and
  Task 4 (v3 datasets/UI) were therefore never run.

Leakage disclosure (from the plan and the analysis doc): the pooled
standardisation and codebook A are fit on all frames, including halves
later used for G-B fingerprints had G-B run, and centred smoothing on
the full recording means frames at a half boundary average across it.
Gate G-A exists precisely to bound the first of these by refitting on
half-1 only; the smoothing disclosure is stated, not hidden.

### Gate G-A — fail (ARI 0.4458 < 0.80)

Criterion: ARI ≥ 0.80 between the labellings of pooled half-2 frames
(n = 3812) by codebook A (fit on all frames) and codebook B (fit on
pooled half-1 frames only, n = 3802, with its own pooled
standardisation).

- **ARI 0.4458 — FAIL**, well below the 0.80 threshold.

Reading: even with one shared, pooled codebook — the construction v3
froze precisely to remove v2's per-bot refits and label permutation —
frame assignments reproduce across halves only moderately. State
definitions remain unstable at this data scale; this is the G-A
interpretation recorded here, and it should not be read as more than
that number supports.

### Gate G-C — fail at τ = 5 and at the τ = 10 fallback

Criterion: pooled microstate CK error ‖P(τ)² − P(2τ)‖∞ < 0.15 at
τ = 5; the single pre-declared fallback τ = 10 is evaluated once, only
if τ = 5 fails.

- τ = 5: CK **0.2637** ≥ 0.15 — FAIL.
- τ = 10 (fallback, evaluated once): CK **0.3636** ≥ 0.15 — FAIL.
- No other τ was tried.

The pooled kernel and macrostates are recorded in
`docs/analysis-v3.md` for the record (microstate → macro assignment
1/0/0/0/2/0), but a G-C failure at both the primary lag and the sole
declared fallback means they are not shipped as a view.

### What this does and does not imply

- It **does** imply that, at the frozen parameters — shared codebook
  (k = 6, seed 0), centred smoothing (window = 5), τ = 5 with the
  declared τ = 10 fallback, on 28/28 bots and 7,614 pooled frames —
  collective microstates are neither reproducible across recording
  halves (G-A) nor Markov-valid (G-C). v3's design fixes (shared
  codebook, smoothing, shared labels) did not produce stable states
  on this data.
- It does **not** imply that the 28 bots are identical, or that no
  bot-level signal exists. Gate G-B — median within-bot split-half
  fingerprint distance < 0.5 × median cross-bot distance, the plan's
  primary scientific gate — sits in Task 3 and was never evaluated,
  because G-A/G-C failed first. The plan pre-registered the honest
  null for G-B: all 28 recordings are the same preparation with no
  condition labels, so a G-B failure might mean there is no bot-level
  signal to find. But an upstream G-A/G-C failure cannot distinguish
  that null from "the state construction is still too unstable at
  this scale," and claiming either would overreach the computed
  numbers.
- What would need to change is therefore open, not settled by this
  run: a stabler state construction (G-A is the binding failure),
  more frames per bot, or different features — each as a new
  pre-registered run with frozen parameters, not post-hoc tuning of
  this one. Until such a run passes G-A and G-C, collective-state
  views stay unbuilt and v3 stands as a recorded negative result.

## 12. v4 status (negative result: Gate G-A fails; Gate G-C passes weakly)

Plan: `docs/superpowers/plans/2026-12-21-v4-hmm-temporal.md`,
pre-registered — its parameter table was committed at `2521077`
(Task 0 freeze) before any v4 code or analysis existed, and the
gates were not changed afterwards. Numbers below are taken from
`docs/analysis-v4.md` (Task 2 gates; G0 from Task 1); no parameter
was tuned to pass.

### What was built

- Task 1 — frozen HMM wrapper (shared diagonal-Gaussian HMM,
  hmmlearn) plus the G0 synthetic-recovery gate.
- Task 2 — pooled fit + Gates G-A and G-C (`docs/analysis-v4.md`):
  model A trained by EM on all 28/28 bots pooled as independent
  sequences (7,614 pooled frames) over the five invariant collective
  features, unsmoothed, with pooled standardisation inside the
  training call; Viterbi decoding per bot; pooled lag-1 kernel
  counted within each bot only and summed over bots. No macrostates.
  Model A converged at 181 EM iterations (frozen `n_iter` = 200,
  tol = 0.0001); no degenerate pooled state.
- Tasks 3–4 were cancelled per the plan's any-gate-fail rule.
  Task 3 (per-bot fingerprints, Gate G-B) and Task 4 (datasets/UI)
  were therefore never run, and **Gate G-B was never evaluated** —
  no fingerprint result, favourable or otherwise, exists for v4.

Leakage disclosure (from the plan and the analysis doc): pooled
standardisation/training of model A includes all frames, including
halves later used for fingerprints had G-B run. Gate G-A's refit
protocol (model B trained on pooled temporal half-1 only, with its
own pooled standardisation) bounds this. Features are unsmoothed, so
no frame averages across the half boundary.

### Gate G0 — pass, implementation validity only

Criterion: on synthetic data with known ground truth, the fitted HMM
recovers the planted states — ARI ≥ 0.80 and aligned transition L1
≤ 0.20.

- ARI **1.0000** ≥ 0.80; aligned transition L1 Σ|diff| **0.0764**
  ≤ 0.20 — PASS.

Scope limit: G0 protects against implementation-faith negatives — it
shows the wrapper can recover states when they exist in the data
generating process it is handed. The synthetic emissions are
trivially separable by design (per review), so G0 is evidence about
implementation correctness only, not about whether the real
recordings contain recoverable 4-state regimes at this scale.

### Gate G-A — fail decisively (ARI 0.2678 < 0.80)

Criterion: ARI ≥ 0.80 between the labellings of pooled half-2 frames
(n = 3812) decoded with model A (fit on all frames) and with model B
(refit via the same training call on pooled temporal half-1 frames
only, n = 3802, own pooled standardisation).

- **ARI 0.2678 — FAIL**, well below the 0.80 threshold.
- Both EM fits converged (model A: 181 iterations; model B: 60
  iterations; frozen `n_iter` = 200, tol = 0.0001, monotone
  log-likelihood in both), so the failure is not an unconverged-fit
  artefact.

Reading: the EM solutions from the two halves disagree substantially
— a state-splitting difference, visible in the differing half-2
state occupancies under A and B recorded in `docs/analysis-v4.md` —
so the HMM regime definitions are not reproducible at this data
scale under the frozen configuration. Temporal decoding did not fix
the reproducibility problem that bound v2 and v3 (v3's pooled G-A
ARI was 0.4458; v4's 0.2678 is lower still, and the two statistics
are not like-for-like with v2's per-bot medians).

### Gate G-C — pass at τ = 1, weak evidence only

Criterion: pooled CK error ‖P(1)² − P(2)‖∞ < 0.15 on Viterbi
sequences; the single pre-declared fallback τ = 2
(‖P(2)² − P(4)‖∞) is evaluated once, only if τ = 1 fails.

- τ = 1: CK **0.0313** < 0.15 — PASS at the primary lag; the
  fallback was not triggered and no other τ was tried.

Caveat (mandatory reading of this pass): this is weak evidence, not
a validation of Markovianity. The CK error is computed on Viterbi
paths of a first-order HMM — a model whose decoded paths are
structured by a sticky first-order kernel by construction (learned
transition diagonal 0.9013–0.9440; pooled lag-1 kernel diagonal
0.9078–0.9484, i.e. ≈ 0.91–0.95 in `docs/analysis-v4.md`) — checked
against a loose 0.15 threshold. A near-identity sticky kernel makes
P(1)² ≈ P(2) easy to satisfy, so the test as configured has limited
discriminating power. The G-C pass must not be presented as strong
evidence that the decoded states are Markov-valid; it also cannot
rescue the run, because G-A failed and the any-gate-fail rule
cancelled Tasks 3–4 regardless.

### What this does and does not imply

- It **does** imply that, at the frozen parameters — shared
  4-state diagonal-Gaussian HMM (hmmlearn defaults declared in the
  plan: `covariance_type=diag`, `n_iter=200`, `tol=0.0001`,
  `random_state=0`, `init_params=stmc`, `min_covar=0.001`), the five
  invariant collective features unsmoothed, τ = 1 with the declared
  τ = 2 fallback, on 28/28 bots and 7,614 pooled frames — HMM regime
  definitions do not reproduce across recording halves (G-A ARI
  0.2678, both fits converged). Three pre-registered constructions
  in a row (per-bot microstates, shared codebook, shared HMM) have
  now failed on reproducibility at this data scale.
- It does **not** imply that HMMs cannot work in principle, that
  temporal information is absent from these recordings, or that the
  28 bots are identical / carry no bot-level signal. Gate G-B was
  never evaluated, because G-A failed first; an upstream G-A failure
  cannot distinguish "no signal to find" from "the state construction
  is still too unstable at this scale," and neither reading is
  claimed here.
- What would need to change is therefore open, not settled by this
  run: a more reproducible state construction, more frames per bot,
  or a different model/configuration — each as a new pre-registered
  run with frozen parameters, not post-hoc tuning of this one. Until
  such a   run passes G-A, collective-state views stay unbuilt and v4
  stands as a recorded negative result.

## 13. v5 status (negative result: Gate G-B fails on distance ratio; Gates G0, G-A, G-C pass)

Plan: `docs/superpowers/plans/2026-12-21-v5-condition-contrast.md`,
pre-registered — its parameter table, gate thresholds, audit
criteria, and fallback order were committed at `3f7051c` (Task 0
freeze) before any audit computation beyond metadata inspection, any
generator run, or any gate; the gates were not changed afterwards.
Numbers below are taken from `docs/analysis-v5-audit.md` (Task 1)
and `docs/analysis-v5.md` (Tasks 2–4); no parameter was tuned to
pass, and the G-B result is reported exactly as computed.

**Scope label (mandatory): toy-synthetic benchmark.** Synthetic-arm
results benchmark *construction recovery under known ground truth*;
toy-arm results additionally carry "toy generator, not BETSE/
biology" labelling. Neither arm licenses biological claims about
xenobots. v5 therefore does not test the Varley recordings again —
it tests whether the frozen v4 HMM construction recovers a planted
condition contrast when ground truth is known, fingerprints are
reproducible, and both are measured at a scale (40 recordings ×
1,000 frames) the real data never offered.

### What was built

- Task 1 — audit + Arm V metric freeze (`docs/analysis-v5-audit.md`):
  metadata-only inspection of the complete frozen candidate list
  (Pai et al. 2026 supplement; Varley et al. 2025 supplement; Zenodo/
  DataCite/Europe PMC searches). Frozen criteria (all required):
  bulk-downloadable cells×frames or trajectories×frames; ≥2
  conditions or per-recording labels; ≥10 recordings/condition (or
  ≥20 labelled); licence permitting reuse; ≥500 frames/recording.
  **No candidate qualified** — Pai fails bulk/labels/count/length,
  Varley fails labels/count/length (28 series of 156–288 frames,
  single condition, no raw movies in the supplement from which
  longer series could be extracted), searches surfaced nothing
  further. Per the frozen decision rule: **Arm S primary**.
  **Arm V not executable**: exhaustive header/full-text inventory of
  the Varley supplement and paper found no per-bot behaviour metric
  (no speed/velocity/displacement/trajectory column anywhere;
  `results.zip` columns are all signal-derived statistics). Arm V
  was recorded skipped-by-audit, not as a null correlation, and no
  proxy metric was invented.
- Task 2 — corpus generation + Gate G0 (`docs/analysis-v5.md`).
  Frozen attempt order: BETSE at pinned commit
  `97b2b070e9b4ff8a6b4eecd484c81d3e80c369f7` first (smoke-run the
  bundled circle config), then the automatic toy fallback on
  documented failure. Attempted and infeasible, documented: the
  pinned commit **does not exist upstream** in `betsee/betse`
  (GitHub API `GET /repos/betsee/betse/commits/97b2b070…` → HTTP 422
  "No commit found for SHA"; fetch/cat-file fail likewise), so the
  pinned smoke cannot be run as frozen. Corroborating unpinned-HEAD
  attempt (BETSE 1.5.1): installed cleanly and the bundled circle
  config ran headless (41.74 s for a 10-frame simulation), which
  extrapolates to ~46 h for the frozen 40 × 1,000-frame corpus on
  this host (~70 min/recording). Unpinned HEAD was not substituted
  for the pinned commit — that would itself break the freeze. The
  frozen fallback therefore fired automatically, with no parameter
  tuning after seeing G0: **toy FitzHugh–Nagumo corpus** in
  `trace_atlas/synthetic.py` (12×12 = 144 cells, von-Neumann periodic
  coupling, dt = 0.1, 4,000 steps recorded every 4 → 1,000 frames;
  control D = 0.15, seeds 1000–1019; blocked D = 0.015, seeds
  2000–2019; 20 recordings/condition, 40 total; reproducible via
  `scripts/generate_v5_corpus.py`, manifest in `data/v5-manifest.json`).
- Task 3 — frozen v4 HMM construction + Gates G-A/G-C: the v4
  pipeline unchanged (five invariant collective features unsmoothed
  — with per-recording per-cell z-scoring applied first, since
  synthetic files store raw voltage — one shared 4-state diagonal-
  Gaussian HMM trained by EM pooled over all 40 recordings/40,000
  frames, Viterbi decoding per recording, pooled lag-1 kernel
  counted within recordings only). Model A converged in 11 iterations
  (frozen `n_iter` = 200); no degenerate pooled state.
- Task 4 — Gate G-B fingerprints + Arm V record (below): per-recording
  fingerprint = HMM occupancy (4) + lag-1 kernel (4×4) from full-model
  Viterbi labels, distance d = L1(occupancy) + L1(kernel).
- Task 5 (datasets/UI) was **cancelled** per the plan's
  no-primary-pass rule, because G-B failed. v5 ships no view.

Leakage disclosure (carried forward): pooled standardisation and
training of model A include all frames, including the halves later
used for fingerprints; G-A's refit protocol (model B on pooled
temporal half-1 only, own standardisation) bounds this, and LORO
centroids exclude the held-out recording. Features are unsmoothed,
so no frame averages across the half boundary.

### Gate G0 — pass: generator contrast + implementation validity only

Criterion: pooled per condition (mean over recordings of per-recording
mean pairwise Pearson correlation of per-cell z-scored traces),
contrast = |control − blocked| ≥ 0.20.

- Control (D = 0.15): 0.876139 (SD 0.036417); blocked (D = 0.015):
  0.445208 (SD 0.043357); **contrast 0.430931 ≥ 0.20 — PASS**.

Scope limit: G0 shows the generator produced the planted synchrony
contrast and the measurement implementation recovers it. Mirroring
v4's G0 caveat: the synthetic emissions are trivially separable by
design, so G0 is evidence about generator contrast and
implementation validity only — it says nothing about whether real
recordings contain recoverable regimes, and nothing biological
follows from it.

### Gate G-A — pass (ARI 0.9266 ≥ 0.80)

Criterion: ARI ≥ 0.80 between pooled half-2 frame labellings (n =
20,000) by model A (fit on all frames) and model B (refit on pooled
temporal half-1 frames only, n = 20,000, own pooled
standardisation).

- **ARI 0.9266 ≥ 0.80 — PASS.** Both EM fits converged (model A:
  11 iterations; model B: 66; frozen `n_iter` = 200, tol = 0.0001);
  recording errors 0/40.

Reading: against v4's 0.2678 on the short Varley recordings
(156–288 frames/bot), decoding reproduces at this data scale
(40 × 1,000-frame toy recordings); recording length vs generator
difference are not isolated by this comparison. This is a statement about the toy corpus
at 40 × 1,000 frames; it does not transfer to the Varley scale,
and half-2 occupancy under B still differs from A in state 1/2
split (5073/2045 vs 2420/5000 in `docs/analysis-v5.md`) even at
ARI 0.9266.

### Gate G-C — pass at τ = 1, weak evidence only

Criterion: pooled Chapman–Kolmogorov error ‖P(1)² − P(2)‖∞ < 0.15
on Viterbi sequences; the single pre-declared fallback τ = 2 is
evaluated once, only if τ = 1 fails.

- τ = 1: CK **0.0058** < 0.15 — **PASS** at the primary lag (pooled
  lag-1 kernel diagonal 0.9573–0.9749); fallback not triggered, no
  other τ tried.

Caveat (mandatory, carried from v4): this is weak evidence, not a
validation of Markovianity. CK on Viterbi-decoded sequences of a
first-order HMM is easy to satisfy: decoded kernels are sticky by
construction (high self-transition mass), which makes
‖P(1)² − P(2)‖ small almost regardless of the true Markovianity of
the underlying process. G-C is reported, not a primary
positive-claim gate.

### Gate G-B — FAIL: accuracy leg passes, distance-ratio leg fails by 0.012

Primary criterion (both legs required): leave-one-recording-out
nearest-centroid accuracy (centroids from training folds only, 19
own-condition + 20 other-condition recordings per fold) ≥ 0.90 **and** median cross-condition
fingerprint distance ≥ 2.0× median within-condition split-half
distance (cross: all 400 control×blocked pairs; within: 40
per-recording temporal-half distances under fixed model A).
Denominator 40 recordings, errors 0 (errors count as failures).

| Quantity | Value | Frozen threshold | Leg |
|---|---|---|---|
| LORO nearest-centroid accuracy | 1.0000 (40/40) | ≥ 0.9 | **pass** |
| Median cross-condition distance | 2.5707 (n = 400) | ≥ 2.0 × within | — |
| Median within-condition split-half distance | 1.2930 (n = 40) | (baseline) | — |
| Ratio cross/within | **1.9881** | ≥ 2.0 | **fail** |

- **G-B FAILS** on the ratio leg, by a margin of 0.012 (1.9881
  computed vs 2.0 frozen), reported exactly as computed with no
  post-hoc tuning. Stated plainly and in full: the accuracy leg
  passes perfectly (40/40), and the distance-ratio leg fails — so
  the primary gate fails.
- Accurate reading: conditions are perfectly separable by
  nearest-centroid on HMM fingerprints, yet within-condition
  split-half variability is ~half the cross-condition distance
  (1.2930 vs 2.5707), failing the frozen 2× reproducibility
  criterion. Fingerprints classify, but they do not reproduce
  across halves of the same recording to the frozen standard.
  Neither softening ("perfect accuracy, so effectively a pass") nor
  dramatising ("no signal") fits the numbers: perfect LORO
  separation and a sub-threshold reproducibility ratio are both
  true, and the second is what the pre-registered primary gate
  required.

Independent per the plan (G-A/G-C passing upstream does not rescue
an upstream-failed or primary-failed run): because G-B failed,
there is no primary positive claim, Task 5 (datasets/UI) was
cancelled, and G0/G-A/G-C passes do not change that.

### Arm V record and exploratory comparator

- **Arm V: skipped-by-audit, not run** (Task 1 freeze above). It is
  recorded as not executable — no metric exists — not as a null
  correlation. No proxy behaviour metric was invented.
- **Exploratory appendix (cannot overturn):** the v1 band-kernel
  fingerprint at lag 10 (per-recording pooled tertiles; 3-band
  occupancy + lag-10 kernel pooled over cells; halves share the
  full-recording band definition), under the identical LORO /
  cross-vs-split-half protocol: accuracy 1.0000 (40/40); median
  cross 0.7738, median within 0.2404, **ratio 3.2193**. It meets both
  numerical thresholds but is labelled exploratory and **cannot
  overturn the primary G-B verdict in either direction**; the
  primary verdict stands as FAIL.

### What this does and does not imply

- It **does** imply that, at the frozen parameters — v4 HMM
  construction unchanged (4-state diagonal-Gaussian, seed 0), five
  invariant collective features unsmoothed, τ = 1 with the declared
  τ = 2 fallback — on a toy FHN corpus with a planted coupling
  contrast (40 recordings × 1,000 frames × 144 cells): the
  implementation validates on generator contrast (G0 0.430931),
  decoding reproduces across halves (G-A ARI 0.9266, vs 0.2678 on
  Varley at 156–288 frames; decoding reproduces at this data scale
  (40 × 1,000-frame toy recordings), recording length vs generator
  difference are not isolated by this comparison), the weak CK check passes (G-C 0.0058,
  sticky-kernel caveat), and conditions classify perfectly by
  nearest-centroid — while fingerprints still do not meet the
  frozen 2× split-half reproducibility criterion (ratio 1.9881 by
  0.012). The binding failure has moved upstream-to-downstream:
  construction/decoding now hold at this scale; fingerprint
  reproducibility across halves is what fails.
- It does **not** imply anything about xenobots, BETSE, or real
  recordings. The executed corpus is a toy FHN generator, not
  biology: the BETSE path was the frozen first choice, was
  attempted and documented infeasible (pinned commit absent
  upstream, HTTP 422; HEAD smoke ~46 h), and the fallback fired
  automatically. Arm R was never executable (no qualifying real
  corpus exists in the audited candidates) and Arm V was never
  executable (no behaviour metric exists in the Varley supplement) —
  so the real-data questions v2–v4 left open (bot-level signal,
  behaviour correlation) remain unanswered, not answered negatively.
  The exploratory lag-10 comparator (ratio 3.2193) changes none of
  this.
- What would need to change is therefore open, not settled by this
  run: a fingerprint construction that reproduces across halves to
  the frozen 2× standard at this scale, and/or a qualifying real
  labelled long-recording corpus, and/or BETSE at feasible scale —
  each as a new pre-registered run with frozen parameters, not
  post-hoc tuning of this one (e.g. no re-running G-B with a
  different distance, lag, or threshold to clear 2.0). Until such a
  run passes its primary gate, collective-state views stay unbuilt
  and v5 stands as a recorded negative result on a toy-synthetic
  benchmark.
