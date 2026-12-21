# Trace Atlas

An independent Orange Tomato prototype: a visualiser for Hoffman's
trace logic applied to Markov kernels — the tool Donald Hoffman said,
in the Trace Institute podcast with Michael Levin (~1:24), does not
yet exist: *"We haven't done it… we don't have a professional level
tool to visualize this."*

**Status: v1.** Synthetic kernels (v0) plus real xenobot calcium data
(v1): all 28 recordings from Varley et al. (2025), processed to pooled
per-cell band kernels. Nothing here is Hoffman's tool or Levin-lab
software. Not endorsed by either.

**v1 headline result.** For every bot and every two-band observer
window (84 combinations), the empirical sampled trace — delete the
hidden band per cell, pool transitions over all cells — matches the
theoretical Schur trace to within **0.010** (median difference 0.003).
The trace formula describes this real Levin-lab data. Caveat: the
pooled lag-1 band kernels are very sticky (diagonal 0.79–0.92), so
they mostly measure autocorrelation at the recording frame rate;
collective-state analysis is v2.

## v2 result — negative (Gate G3 fails)

v2 asked whether collective microstates (mode B, `RESEARCH.md` §3) give
xenobots stable, Markov-valid "neighbourhoods" that the lag-1 pooled band
kernels cannot. They do not, on this data, at the parameters fixed before
the run — stated plainly: **Gate G3 fails, and per plan the v2 datasets
and UI (Tasks 5–6) were not built.**

- **Gate G1 fails at every lag.** Lag-τ pooled band-kernel fingerprints are
  noise-dominated: the median cross-bot L1 distance never reaches 2× the
  median within-bot split-half distance (ratios for τ = 1, 2, 5, 10, 20, 40:
  1.26, 1.19, 0.95, 0.75, 0.63, 0.58). Numbers:
  [`docs/analysis-lag-sweep.md`](docs/analysis-lag-sweep.md).
- **Gate G3 fails at τ = 5** (k = 4 seeded microstates on invariant
  collective features; spectral 2-macrostates; CK = ‖P(τ)² − P(2τ)‖∞):
  only **2 of 28 bots** satisfy both macro CK < 0.15 and split-half macro
  ARI ≥ 0.6, against a majority requirement of ≥ 15. Macro CK < 0.15 on
  11/28 bots (median 0.1412); ARI ≥ 0.6 on 2/28 (median 0.0595); micro
  CK < 0.15 on 0/28 (median 0.4271). Seven bots errored on transient
  states (no outgoing lag-5 pairs, or a macrostate of zero stationary
  mass) and are counted as failures; among the 21 computed bots the tally
  is 2/21, so the verdict is unchanged. No thresholds were tuned to pass.
  Numbers: [`docs/analysis-v2-validation.md`](docs/analysis-v2-validation.md).
- **What would need to change:** a stabler state construction (the
  split-half ARI median of 0.0595 says the macrostates themselves do not
  reproduce across halves of the same recording), and/or more frames per
  bot (series here are 156–288 frames, thin for a 4-state kernel at τ = 5
  with a 2τ check), and/or different features than the invariant
  collective set used at Gate G2. Until one of those changes passes G3,
  v2 stays a recorded negative result, not a shipped view.

## v3 result — negative (Gates G-A and G-C fail)

v3 was the pre-registered re-plan after v2: one shared codebook learned
from all 7,614 pooled frames (28/28 bots) on centred-smoothed invariant
collective features, instead of per-bot refits — parameters frozen at
commit `b935717` before any v3 analysis, gates unchanged, nothing tuned
to pass. It also fails, so per the plan's decision rule Tasks 3–4
(fingerprints/Gate G-B, datasets/UI) were cancelled and this is a
recorded negative result, not a shipped view. The shared codebook
and its standardisation were fit on all frames (including halves
later used for fingerprints), with Gate G-A bounding this by
refitting on half-1 only.

- **Gate G-A fails** (shared codebook reproducibility, ARI ≥ 0.80
  required): pooled half-1 frames refit a codebook B; pooled half-2
  frames assigned by the full-data codebook A and by B agree only
  moderately — **ARI 0.4458** (half-1 n = 3802, half-2 n = 3812), well
  below 0.80.
- **Gate G-C fails** (microstate Chapman–Kolmogorov, < 0.15 required):
  CK error ‖P(τ)² − P(2τ)‖∞ = **0.2637 at τ = 5**, and **0.3636** at the
  single pre-declared τ = 10 fallback (evaluated once, only because
  τ = 5 failed). Both are ≥ 0.15; no other τ was tried.
- Numbers: [`docs/analysis-v3.md`](docs/analysis-v3.md); plan:
  [`docs/superpowers/plans/2026-12-21-v3-shared-codebook.md`](docs/superpowers/plans/2026-12-21-v3-shared-codebook.md).

**What this does and does not imply.** It does imply that, at the
frozen parameters and this data scale (28/28 bots, 7,614 pooled
frames, series of 156–288 frames per bot), even pooled codebook
assignments are only moderately reproducible across halves of the
recordings (ARI 0.4458) — state definitions remain unstable here, and
the pooled microstate kernel is not Markov-valid at τ = 5 or at the
τ = 10 fallback. It does **not** imply that the 28 bots are identical
or that no bot-level signal exists: Gate G-B (whether per-bot
fingerprints differ beyond within-bot noise) was never evaluated,
because G-A/G-C failed first. The plan pre-registered that honest
null — all 28 recordings are the same preparation with no condition
labels, so there may simply be no bot-level signal to find — but a
G-A/G-C failure upstream of G-B cannot distinguish that null from
"the state construction is still too unstable at this scale." Neither
reading licenses a claim beyond the numbers above; a different
construction would be a new pre-registered run, not a post-hoc
substitution.

## v4 result — negative (Gate G-A fails; Gate G-C passes weakly)

v4 was the pre-registered re-plan after v3, changing the one
construction dimension v3 did not try: temporal decoding. One shared
diagonal-Gaussian HMM (4 states, hmmlearn) was trained by EM on the
five invariant collective features pooled over all bots (unsmoothed),
and Viterbi-decoded per bot — instead of per-frame clustering.
Parameters were frozen at commit `2521077` before any v4 code or
analysis existed; nothing was tuned to pass. Gate G-A fails, so per
the plan's any-gate-fail rule Tasks 3–4 (fingerprints/Gate G-B,
datasets/UI) were cancelled. This is a recorded negative result, not
a shipped view. The pooled standardisation/training of the full-data
model A includes all frames (including halves later used for
fingerprints, had they run), with Gate G-A's refit protocol bounding
this.

- **Gate G0 passes — implementation validity only.** On synthetic
  data with known ground truth, the frozen wrapper recovers the
  planted states (ARI **1.0000** ≥ 0.80; aligned transition L1
  **0.0764** ≤ 0.20). Scope limit: this shows the implementation can
  recover states when they are there to be recovered — the synthetic
  emissions are trivially separable by design, so G0 says nothing
  about whether real recordings contain recoverable 4-state regimes.
- **Gate G-A fails decisively** (half-1-refit decoding agreement,
  ARI ≥ 0.80 required): model B refit on pooled temporal half-1
  frames (n = 3802) and model A decode pooled half-2 frames
  (n = 3812) — **ARI 0.2678**, well below 0.80. Both EM fits converged
  (model A: 181 iterations, model B: 60, of the frozen 200), so this
  is not an unconverged-fit artefact: the EM solutions from the two
  halves disagree substantially (a state-splitting difference), and
  the HMM regime definitions are not reproducible at this data scale
  under the frozen configuration.
- **Gate G-C passes at τ = 1 — weak evidence only.** CK error
  ‖P(1)² − P(2)‖∞ = **0.0313** < 0.15, so the single pre-declared
  τ = 2 fallback was not triggered. Caveat, stated plainly: this is
  not strong evidence of Markovianity. The CK error is computed on
  Viterbi paths of a first-order HMM whose learned kernel is very
  sticky (diagonal ≈ 0.91–0.95 in `docs/analysis-v4.md`), checked
  against a loose 0.15 threshold; such a test has limited
  discriminating power, and the pass should not be read as the
  decoded states being validated.
- **Gate G-B was never evaluated.** Because G-A failed, per-bot
  fingerprints were never computed; no claim about bot-level
  differences (or their absence) follows from v4.
- Numbers: [`docs/analysis-v4.md`](docs/analysis-v4.md); plan:
  [`docs/superpowers/plans/2026-12-21-v4-hmm-temporal.md`](docs/superpowers/plans/2026-12-21-v4-hmm-temporal.md).

**What this does and does not imply.** It does imply that, at the
frozen parameters and this data scale (28/28 bots, 7,614 pooled
frames, series of 156–288 frames per bot), temporally-decoded HMM
regime definitions do not reproduce across recording halves
(ARI 0.2678). It does **not** imply that HMMs cannot work in
principle, that temporal information is absent from these recordings,
or that the bots carry no signal — G-B was never run, and a G-A
failure upstream of it cannot distinguish those readings. A different
configuration would be a new pre-registered run, not a post-hoc
substitution.

## v5 result — negative (Gate G-B fails on distance ratio by 0.012; Gates G0, G-A, G-C pass)

v5 was the pre-registered condition-contrast re-plan after v4:
audit-first selection of a labelled long-recording corpus, then the
frozen v4 HMM construction (unchanged) tested for condition recovery
under known ground truth. Parameters and gates were frozen at commit
`3f7051c` before the audit computed anything beyond metadata; nothing
was tuned to pass. Gate G-B fails, so per the plan's no-primary-pass
rule Task 5 (datasets/UI) was cancelled. This is a recorded negative
result, not a shipped view. The pooled standardisation/training of
the full-data model A includes all frames (including halves used for
fingerprints), with Gate G-A's refit protocol bounding this.

- **Arm decision (audit): Arm S primary; Arm V not executable.** No
  real candidate met all frozen criteria (bulk time series; ≥2
  conditions or labels; ≥10 recordings/condition; licence;
  ≥500 frames/recording): Pai et al. (2026) fails bulk/labels/count/
  length, Varley et al. (2025) fails labels/count/length (156–288
  frames, single condition, no raw movies in the supplement), and
  Zenodo/DataCite/Europe PMC searches surfaced no qualifying corpus
  ([`docs/analysis-v5-audit.md`](docs/analysis-v5-audit.md)). Arm V
  is not executable: no per-bot behaviour metric (speed/velocity/
  displacement/trajectory, file + column + units) exists in the
  Varley supplement or paper, and none can be derived from it — it
  was recorded skipped-by-audit, not as a null correlation.
- **Generator path: toy FHN fallback fired automatically.** The
  frozen first choice, BETSE at pinned commit
  `97b2b070e9b4ff8a6b4eecd484c81d3e80c369f7`, could not be run as
  frozen: that commit does not exist upstream in `betsee/betse`
  (GitHub API returns HTTP 422, "No commit found for SHA"). A
  corroborating unpinned-HEAD smoke ran (BETSE 1.5.1) and extrapolated
  to ~46 h for the frozen 40-recording corpus on this host, so the
  BETSE path was infeasible either way. Per the frozen fallback order
  the corpus is therefore the toy FitzHugh–Nagumo generator
  (12×12 cells, control D = 0.15 vs blocked D = 0.015, 20 recordings
  per condition × 1,000 frames). **Scope: toy-synthetic benchmark of
  construction recovery under known ground truth — not BETSE and not
  biology; neither arm licenses biological claims about xenobots.**
- **Gate G0 passes — generator contrast + implementation validity
  only.** Pooled mean pairwise per-cell correlation: control
  0.876139 vs blocked 0.445208, **contrast 0.430931 ≥ 0.20**. Scope
  limit (mirroring v4's G0): this shows the generator produced the
  planted synchrony contrast and the measurement code recovers it —
  the synthetic emissions are trivially separable by design, so G0
  says nothing about real recordings.
- **Gate G-A passes** (half-1-refit decoding agreement, ARI ≥ 0.80
  required): **ARI 0.9266**. Against v4's 0.2678 on the short Varley
  recordings, this shows decoding stability at this data scale
  (40 recordings × 1,000 frames): the long recordings fix what the
  split-half reproducibility test measures.
- **Gate G-C passes at τ = 1 — weak evidence only.** CK error
  ‖P(1)² − P(2)‖∞ = **0.0058** < 0.15, so the single pre-declared
  τ = 2 fallback was not triggered. Caveat, stated plainly (carried
  from v4): a CK pass on Viterbi-decoded sequences is weak evidence —
  HMM-decoded kernels are sticky, which makes ‖P(1)² − P(2)‖ small
  almost regardless of true Markovianity. G-C is reported, not a
  primary positive-claim gate.
- **Gate G-B fails — both legs stated.** PRIMARY: leave-one-
  recording-out nearest-centroid accuracy **1.0000 (40/40) ≥ 0.90 —
  pass leg**; median cross-condition fingerprint distance 2.5707 vs
  median within-condition split-half distance 1.2930, **ratio
  1.9881 < 2.0 — fail leg**, missing the frozen threshold by 0.012.
  Both legs required, so G-B fails, reported exactly as computed
  with no post-hoc tuning. The accurate statement is narrow:
  conditions are perfectly separable by nearest-centroid on
  fingerprints, yet within-condition split-half variability is ~half
  the cross-condition distance, failing the frozen 2× reproducibility
  criterion. That is neither a pass softened by the perfect accuracy
  nor a "no signal" reading the accuracy contradicts.
- **Exploratory comparator (cannot overturn).** A v1 lag-10 band
  fingerprint under the identical protocol gives LORO accuracy
  1.0000 and ratio **3.2193** (cross 0.7738 / within 0.2404). It is
  labelled exploratory in [`docs/analysis-v5.md`](docs/analysis-v5.md)
  and cannot overturn the primary G-B verdict in either direction.
- Numbers: [`docs/analysis-v5.md`](docs/analysis-v5.md),
  [`docs/analysis-v5-audit.md`](docs/analysis-v5-audit.md); plan:
  [`docs/superpowers/plans/2026-12-21-v5-condition-contrast.md`](docs/superpowers/plans/2026-12-21-v5-condition-contrast.md).

**What this does and does not imply.** It does imply that, on this
toy corpus at the frozen parameters, the v4 HMM construction passes
implementation contrast (G0), split-half decoding reproducibility
(G-A), and the weak CK check (G-C), classifies conditions perfectly
by nearest-centroid, and still fails the frozen 2× fingerprint
reproducibility criterion (ratio 1.9881) — so no primary pass, and
Task 5 UI was cancelled. It does **not** imply anything about
xenobots or real recordings: the corpus is a toy FHN generator (the
BETSE path was attempted and infeasible, above), and Arm V/Arm R were
never executable on the available real data. A different
configuration would be a new pre-registered run, not a post-hoc
substitution.

## What it does

- Renders a Markov kernel as an interactive graph (Sigma.js/WebGL):
  nodes sized by stationary probability, edges by transition
  probability, colours by community.
- **Observer window:** toggle which states are visible. The Schur
  trace `p_A = a + b(I−c)⁻¹d` (Hoffman, Prakash & Chattopadhyay 2025,
  eq. 12) recomputes live in the browser.
- Shows three matrices side by side: the raw visible block `a`, the
  Schur trace `p_A`, and the empirical sampled trace (hidden states
  deleted from the run) — the finite-sample estimate the paper warns
  about, kept visible instead of smoothed away.
- **Walk playback:** scrub or play a simulated run; the walker and its
  recent trail are highlighted, including steps through hidden states.

## Run it

```bash
# from this folder — data is fetched over HTTP, file:// will not work
python -m http.server 8765
# open http://localhost:8765/
```

Needs internet for the Sigma.js/graphology CDN bundles. The Python
side needs only numpy (and pytest for the tests):

```bash
python -m pytest tests/ -q          # maths verification (20 tests)
python scripts/generate_v0.py       # regenerate data/v0.json (synthetic)
python scripts/fetch_calcium.py     # fetch raw supplement -> data/raw/ (gitignored, CC BY-NC)
python scripts/generate_v1.py       # regenerate data/v1.json (derived aggregates)
```

## Layout

| Path | What |
|---|---|
| `index.html`, `styles.css`, `app.js` | Static frontend (Sigma.js via CDN import map, no build step) |
| `trace_atlas/kernel.py` | Reference implementation: Schur trace, sampled trace, stationary distribution |
| `trace_atlas/calcium.py` | Calcium traces → band states, pooled counts/kernels, pooled sampled counts per window |
| `tests/test_kernel.py`, `tests/test_calcium.py` | Tests against Hoffman et al. (2025) examples + hand-checked calcium fixtures |
| `scripts/generate_v0.py` | Deterministic synthetic datasets → `data/v0.json` |
| `scripts/fetch_calcium.py` | Fetch Varley et al. (2025) supplement from Europe PMC → `data/raw/` (CC BY-NC, gitignored) |
| `scripts/generate_v1.py` | 28 xenobot recordings → `data/v1.json` (derived aggregates only + attribution) |
| `data/v0.json` | Paper `Q_rgb` kernel + synthetic 12-state kernel, with simulated runs |
| `data/v1.json` | Real data: per-bot pooled Low/Mid/High band kernels, pooled counts, delete-hidden counts per window, exemplar-cell band sequence |
| `RESEARCH.md` | Build research: formalism, data, libraries, validation gates, roadmap |

## Known discrepancy in the source paper

The preprint's eq. 9 row 2 (`.7071/.2929`) does not follow from its
own eq. 8 matrix and eq. 12 formula; the verified Schur value is
`.6778/.3222`. Documented in `RESEARCH.md` §1 and
`tests/test_kernel.py`. Row 1 and the eq. 14 example match exactly.

## Roadmap

- ~~**v1:** real xenobot Ca²⁺ series in per-cell band states~~ — done:
  all 28 bots, pooled kernels + per-window delete-hidden counts.
- ~~**v2:** collective microstates (MSM-style) per bot~~ — attempted,
  **negative result**: Gate G1 fails at every lag (cross-bot/split-half
  ratios 0.58–1.26, never ≥ 2×) and Gate G3 fails at τ = 5 (2/28 bots,
  majority ≥ 15 required, pass both macro CK < 0.15 — median 0.1412,
  11/28 — and split-half macro ARI ≥ 0.6 — median 0.0595, 2/28; micro
  CK < 0.15 on 0/28, median 0.4271; 7 bots errored on transient states
  and count as failures, 2/21 among computed). Per plan, Tasks 5–6
  (v2 datasets/UI) were skipped. Plan:
  [`docs/superpowers/plans/2026-12-21-v2-neighbourhoods.md`](docs/superpowers/plans/2026-12-21-v2-neighbourhoods.md);
  numbers: [`docs/analysis-lag-sweep.md`](docs/analysis-lag-sweep.md),
  [`docs/analysis-v2-validation.md`](docs/analysis-v2-validation.md).
  Next attempt needs a stabler state construction, more frames, or
  different features — see the v2 section above.
- ~~**v3 (re-plan, pre-registered):** shared-codebook collective states~~
  — attempted, **negative result**: one shared codebook from all 7,614
  pooled frames (28/28 bots), parameters frozen at commit `b935717`
  before analysis, gates unchanged, nothing tuned. Gate G-A fails
  (ARI 0.4458 < 0.80) and Gate G-C fails (CK 0.2637 at τ = 5; 0.3636 at
  the single pre-declared τ = 10 fallback; both ≥ 0.15). Per plan,
  Tasks 3–4 (Gate G-B fingerprints, datasets/UI) were cancelled; G-B
  was never evaluated, so no claim about bot-level differences follows
  — see the v3 section above. Plan:
  [`docs/superpowers/plans/2026-12-21-v3-shared-codebook.md`](docs/superpowers/plans/2026-12-21-v3-shared-codebook.md);
  numbers: [`docs/analysis-v3.md`](docs/analysis-v3.md).
- ~~**v4 (re-plan, pre-registered):** HMM temporal states~~ —
  attempted, **negative result**: one shared diagonal-Gaussian HMM
  (4 states, hmmlearn) decoded per bot instead of per-frame
  clustering, parameters frozen at commit `2521077` before analysis,
  nothing tuned. G0 passes (ARI 1.0000, transition L1 0.0764 —
  implementation validity only, on trivially separable synthetic
  emissions). Gate G-A fails decisively (ARI 0.2678 < 0.80, both EM
  fits converged), so Tasks 3–4 were cancelled and Gate G-B was
  never evaluated — no fingerprint claims follow. Gate G-C passes at
  τ = 1 (CK 0.0313 < 0.15, fallback not triggered) but is weak
  evidence only: CK on Viterbi paths of a sticky first-order HMM
  (diagonal ≈ 0.91–0.95) against a loose threshold has limited
  discriminating power. See the v4 section above. Plan:
  [`docs/superpowers/plans/2026-12-21-v4-hmm-temporal.md`](docs/superpowers/plans/2026-12-21-v4-hmm-temporal.md);
  numbers: [`docs/analysis-v4.md`](docs/analysis-v4.md).
- ~~**v5 (re-plan, pre-registered):** condition-contrast benchmark~~ —
  attempted on the toy FHN fallback corpus, **negative result**:
  audit selected Arm S (no real candidate qualified; Arm V not
  executable — no behaviour metric exists in the Varley supplement),
  pinned BETSE commit `97b2b07…` is absent upstream (HTTP 422) and
  the HEAD smoke extrapolated to ~46 h, so the frozen toy fallback
  fired automatically. Parameters frozen at commit `3f7051c`,
  nothing tuned. G0 passes (contrast 0.430931 ≥ 0.20, generator/
  implementation scope only), G-A passes (ARI 0.9266 ≥ 0.80, vs
  0.2678 on Varley), G-C passes weakly (CK 0.0058 < 0.15 at τ = 1;
  sticky decoded kernels). **Gate G-B fails**: LORO accuracy
  1.0000 (40/40) passes its leg, but the cross/within distance ratio
  is 1.9881 < 2.0 (medians 2.5707 / 1.2930) — conditions perfectly
  separable by nearest-centroid, yet within-condition split-half
  variability is ~half the cross-condition distance, failing the
  frozen 2× criterion by 0.012. Task 5 UI cancelled (no primary
  pass). Toy-synthetic scope only — construction recovery, not
  biology. See the v5 section above. Plan:
  [`docs/superpowers/plans/2026-12-21-v5-condition-contrast.md`](docs/superpowers/plans/2026-12-21-v5-condition-contrast.md);
  numbers: [`docs/analysis-v5.md`](docs/analysis-v5.md),
  [`docs/analysis-v5-audit.md`](docs/analysis-v5-audit.md).
- **Policy-level view** (Markov over windows) — our labelled extension
  of the Trace Whitepaper; Hoffman's "duration-resolved" variant is
  not public and is not claimed here.

See `RESEARCH.md` for sources and validation gates.
