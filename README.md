# Trace Atlas

An independent Orange Tomato prototype: a visualiser for Hoffman's
trace logic applied to Markov kernels — the tool Donald Hoffman said,
in the Trace Institute podcast with Michael Levin (~1:24), does not
yet exist: *"We haven't done it… we don't have a professional level
tool to visualize this."*

**Status: v0 spike.** Synthetic kernels and simulated runs only. No
biological data yet, and nothing here is Hoffman's tool or Levin-lab
software. Not endorsed by either.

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
python -m pytest tests/ -q          # maths verification
python scripts/generate_v0.py       # regenerate data/v0.json
```

## Layout

| Path | What |
|---|---|
| `index.html`, `styles.css`, `app.js` | Static frontend (Sigma.js via CDN import map, no build step) |
| `trace_atlas/kernel.py` | Reference implementation: Schur trace, sampled trace, stationary distribution |
| `tests/test_kernel.py` | Tests against the worked examples in Hoffman et al. (2025) |
| `scripts/generate_v0.py` | Deterministic synthetic datasets → `data/v0.json` |
| `data/v0.json` | Paper `Q_rgb` kernel + synthetic 12-state kernel, with simulated runs |
| `RESEARCH.md` | Build research: formalism, data, libraries, validation gates, roadmap |

## Known discrepancy in the source paper

The preprint's eq. 9 row 2 (`.7071/.2929`) does not follow from its
own eq. 8 matrix and eq. 12 formula; the verified Schur value is
`.6778/.3222`. Documented in `RESEARCH.md` §1 and
`tests/test_kernel.py`. Row 1 and the eq. 14 example match exactly.

## Roadmap

- **v1:** one real xenobot Ca²⁺ series (Varley et al. 2025 supplement,
  CC BY-NC — fetch script, no vendored data) in per-cell band states.
- **v2:** collective microstates (MSM-style, deeptime), all 28 bots,
  "generate walk" sampling.
- **v3:** policy-level view (Markov over windows) — our labelled
  extension of the Trace Whitepaper; Hoffman's "duration-resolved"
  variant is not public and is not claimed here.

See `RESEARCH.md` for sources and validation gates.
