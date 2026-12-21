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
