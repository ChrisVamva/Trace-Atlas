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
- **v2:** collective microstates (MSM-style) per bot — the lag-1 band
  kernels are autocorrelation-dominated, so collective states are
  needed to ask Levin's neighbourhood question. Plan with measured
  lag diagnostic and decision gates:
  [`docs/superpowers/plans/2026-12-21-v2-neighbourhoods.md`](docs/superpowers/plans/2026-12-21-v2-neighbourhoods.md).
  **Negative result (Task 4):** Gate G3 fails at τ=5 — only 2 of 28
  bots satisfy both macro CK < 0.15 and split-half macro ARI ≥ 0.6
  (median macro ARI 0.06; median micro CK 0.43), so per plan the v2
  datasets/UI were not built. Numbers:
  [`docs/analysis-v2-validation.md`](docs/analysis-v2-validation.md).
- **v3:** policy-level view (Markov over windows) — our labelled
  extension of the Trace Whitepaper; Hoffman's "duration-resolved"
  variant is not public and is not claimed here.

See `RESEARCH.md` for sources and validation gates.
