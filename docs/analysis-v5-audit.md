# v5 audit — condition-contrast corpus selection + Arm V metric freeze (Task 1)

Pre-registration: `docs/superpowers/plans/2026-12-21-v5-condition-contrast.md`,
frozen at commit `3f7051c` (2026-12-21) before this audit. This doc is the
Task 1 record required by that plan. **Arm decision: Arm S (synthetic) is
primary. Arm V is not executable (no per-bot behaviour metric exists in the
Varley supplement/paper).** Both conclusions follow from the frozen criteria
below, applied to metadata only.

**Audit discipline honoured:** this task inspected metadata, supplement
listings, archive inventories, CSV/XLSX headers, `.npy` shapes, MP4 box
metadata, licence and data-availability texts, and search-API hit counts.
No gate quantity (correlation with outcomes, fingerprint, HMM fit, condition
separability, or any signal-content statistic) was computed on any candidate
corpus before this decision was recorded.

## Frozen criteria (verbatim from the pre-registered plan)

Audit candidates (complete list — no additions after Task 0):

1. Pai et al. (2026, *Science Advances*, PMC13885355) supplement.
2. Varley et al. (2025) supplement (PMC12520083), including whether raw
   calcium movies allow longer extraction and the exact per-bot behaviour
   metric for Arm V.
3. Zenodo / DataCite / Europe PMC searches with queries recorded here.

Qualifying criteria (**all required**): (a) bulk-downloadable time series,
cells×frames or trajectories×frames extractable; (b) ≥2 conditions **or**
per-recording behaviour/physiology labels; (c) ≥10 recordings per condition
(or ≥20 labelled recordings); (d) licence permits reuse with attribution in
a public non-commercial repo; (e) ≥500 frames/recording after extraction.
Decision: any candidate qualifies → Arm R primary; none qualifies → Arm S.

## Candidate 1 — Pai et al. (2026), PMC13885355

Source: Pai et al., "Behavioral, physiological, and transcriptional
mechanisms of memory in a synthetic living construct", *Science Advances*
12, eaeh4397 (2026), DOI 10.1126/sciadv.aeh4397, PMCID PMC13885355.
Licence (paper header): CC BY-NC 4.0 — criterion (d) satisfiable.

Exact sources inspected:

- `https://pmc.ncbi.nlm.nih.gov/articles/PMC13885355/` (full text: licence,
  conditions, imaging methods, data-availability statement).
- `https://www.ebi.ac.uk/europepmc/webservices/rest/PMC13885355/supplementaryFiles`
  (outer supplement zip, 219,754,860 bytes; inner listings below).
- Inner archives listed: `sciadv.aeh4397_sm.pdf` (237,368 bytes, 4 pp.),
  `sciadv.aeh4397_data_s1_and_s2.zip` (16,865 bytes), and
  `sciadv.aeh4397_movies_s1_to_s20.zip` (217,931,990 bytes; 20 MP4s,
  1.3–35.3 MB each), plus figure images.

Supplement contents (from the SM PDF legends and workbook structure):

- Data S1 (`aeh4397_data_s1.xlsx`, one sheet, dim A1:D63, 58 rows): "List of
  stimuli tried" — a stimulus list, not time-series data.
- Data S2 (`aeh4397_data_s2.xlsx`, one sheet, dim A1:D63, 58 rows): genes
  significantly changed after stimulation — a differential-expression list,
  not time-series data.
- Movies S1–S20: *representative* recordings/collages (motion, cilia,
  tracer/PIV flow fields, calcium dynamics), each described in its legend
  as "representative". The PIV movies are explicitly "over 40 frames".
  MP4 container metadata (mvhd/stts boxes) gives 5.3–37.9 s playback
  durations; behaviour movies were compiled at 30 fps from 1 frame/2 s
  captures (methods), so MP4 sample counts are playback frames, not
  recording frames.
- Data-availability statement: RNA-seq at GSE320387; "All data and code
  needed to evaluate and reproduce the results … are present in the paper
  and/or the Supplementary Materials." No per-bot trace dataset is
  deposited.

Study design in the paper (for the record): conditions are chemical stimuli
(embryo extract, ATP, vehicle/food-colouring control). Calcium imaging
(GCaMP6s, images every 10 s, 15 min recordings ≈ 90 frames/recording)
covered N=30 xenobots + N=22 age-matched embryos at baseline, and stimulus
experiments at N=5 (embryo extract) / N=4 (ATP). Behaviour was quantified
as rotations/minute (manual counts) and Noldus Ethovision angular velocity.
None of these per-recording series is in the supplement in bulk form.

| Criterion | Verdict | Evidence |
|---|---|---|
| (a) bulk time series | **FAIL** | Supplement holds representative MP4s + two small summary XLSXs; no cells×frames/trajectories×frames dataset for the studied recordings. |
| (b) ≥2 conditions or labels | **FAIL** (as downloadable corpus) | Conditions exist in the study design, but no labelled bulk recordings are deposited to apply them to. |
| (c) ≥10 recordings/condition | **FAIL** | Bulk corpus absent; as studied, stimulus calcium N=5/N=4 per condition. |
| (d) licence | PASS | CC BY-NC 4.0 with attribution, non-commercial public repo. |
| (e) ≥500 frames/recording | **FAIL** | Calcium sampled every 10 s over 15 min ≈ 90 frames; PIV movies "over 40 frames"; MP4s are compiled playback, not ≥500-frame recordings. |

**Pai et al. supplement does not qualify.** (Note: contrary to the planning
assumption of "trained vs untrained", the paper's contrast is chemical
stimulus vs control; this does not affect the verdict, which fails on
(a)/(c)/(e) regardless.)

## Candidate 2 — Varley et al. (2025), PMC12520083

Source: Varley et al., "Identification of brain-like complex information
architectures in embryonic tissue of *Xenopus laevis* organoids",
*Communicative & Integrative Biology* 18(1):2568307 (2025), DOI
10.1080/19420889.2025.2568307, PMCID PMC12520083. Licence: CC BY-NC
(http://creativecommons.org/licenses/by-nc/4.0/) — criterion (d) satisfiable.

Exact sources inspected:

- `https://pmc.ncbi.nlm.nih.gov/articles/PMC12520083/` (full text: licence,
  imaging methods, data-availability statement).
- `https://www.ebi.ac.uk/europepmc/webservices/rest/PMC12520083/supplementaryFiles`
  (outer zip: 214 entries — 193 JPG, 20 GIF, and one archive,
  `KCIB_A_2568307_SM1148.zip`, 18,671,442 bytes; no movie/video files).
- Inner `KCIB_A_2568307_SM1148.zip` contents (complete inventory):
  `brain_vs_xenobot_si.pdf.zip` (11,624,935 bytes → one 83-page PDF),
  `calcium_data.tar.gz` (6,609,522 bytes), `results.zip` (431,760 bytes).
- `data/raw/calcium_data/` in this worktree (the same 28 `.npz` files,
  already fetched gitignored under CC BY-NC).

`calcium_data.tar.gz`: 28 `.npz` files, `xenobot_series_01.npz` …
`_32.npz` (non-contiguous). Each holds one float64 (`<f8`) matrix; shapes
read from `.npy` headers only (no array data analysed): cells 28–293 ×
frames **156–288** (frames min 156, max 288 across the 28 recordings).
The paper's methods describe 15 min imaging with one Z-stack projection
every 10 s; the shipped series are longer than that nominal protocol but
still ≤288 frames. **The supplement contains no raw calcium movies** (no
video files in the outer or inner archives), so longer traces cannot be
re-extracted from it — the shipped 156–288-frame series are the maximum
available. The paper is single-condition (basal xenobots, no perturbation
arms, no per-recording labels).

| Criterion | Verdict | Evidence |
|---|---|---|
| (a) bulk time series | PASS | 28 bulk `.npz` cells×frames matrices in `calcium_data.tar.gz`. |
| (b) ≥2 conditions or labels | **FAIL** | Single condition (basal xenobots); no per-recording behaviour/physiology labels anywhere in paper or supplement (see Arm V below). |
| (c) ≥10 recordings/condition or ≥20 labelled | **FAIL** | 28 recordings but unlabelled and single-condition, so neither branch is met. |
| (d) licence | PASS | CC BY-NC with attribution in a public non-commercial repo (existing fetch-script practice). |
| (e) ≥500 frames/recording | **FAIL** | All 28 recordings are 156–288 frames; no raw movies in the supplement to extract longer series. |

**Varley supplement does not qualify as an Arm R corpus** (fails b, c, e).

### Arm V metric freeze — result: no metric exists; Arm V not executable

The plan requires freezing an exact per-bot behaviour metric (file +
column + units) from the Varley supplement/paper, or recording Arm V as
not executable with evidence. Evidence of absence, from exhaustive
inspection of everything the supplement contains:

1. **`results.zip` (9 CSVs) — complete header inventory.** `autocorr_results.csv`
   (`autocorr,pval,type,idx`), `bte_results.csv` (`density,bte,type,status`),
   `fc_modularity_results.csv` (`data_type,idx,Q,null,quality,num_communities,community_size`),
   `oinfo.csv` (`oinfo,null_oinfo,oinfo_pval,oinfo_rate,null_oinfo_rate,oinfo_rate_pval,size`),
   `phi_results.csv` (`phir,type,status`), `rss_results.csv`
   (`type,rss,status,pvalue`), `tc_dtc_results.csv`
   (`tc,tc_prop_sig,type,status,dtc,dtc_prop_sig`), `tse_results.csv`
   (`type,tse,status,idx,pvalue`), `within_between.csv`
   (`type,within_mean,within_med,between_mean,between_med,pval,delta_mean,delta_med`).
   Every column is a statistic derived from the calcium/fMRI signals
   themselves (autocorrelation, information-theoretic measures, modularity,
   spatial community embedding). None is a locomotion/behaviour measurement;
   there is no speed, velocity, displacement, or trajectory column in any
   file. (The `autocorr` column in `autocorr_results.csv` is a calcium-trace
   autocorrelation, not behaviour, and is rejected as an Arm V metric.)
2. **Paper full text** (PMC12520083): zero occurrences of "velocity",
   "speed", "displacement", or "locomotion"; "behaviour*" occurs only in
   generic discussion of brains/cognition. Methods describe segmentation
   on frame-averaged images because "there was little movement between
   frames" — no tracking or behavioural quantification is reported. The
   data-availability statement promises only "calcium time series …
   tables of results used to create the figures", which is exactly the
   supplement inventory above.
3. **Supplementary PDF** (`brain_vs_xenobot_si.pdf`, 83 pages): zero
   occurrences of "velocity", "speed", "behaviour", "displacement",
   "locomotion", "trajectory", "movement", "motile" (full-text extraction
   searched).
4. **Extraction code linked from the paper**
   (`https://github.com/caitlingrasso/calcium-signal-extraction`, file tree:
   `README.md`, `segModel.py`): README describes segmenting cells and
   extracting calcium series; `segModel.py` computes cell centroids once
   at t=0 as a segmentation aid. No behaviour metric, no tracking output.
5. **Supplement completeness:** the Europe PMC outer archive and the inner
   SM1148 zip contain only figure images, the SI PDF, `calcium_data.tar.gz`,
   and `results.zip` — there is no tracking/behaviour file to have missed.

**Frozen Arm V outcome: Arm V is not executable.** No per-bot behaviour
metric (file/column/units) exists in the Varley supplement or paper, and
none can be derived from the shipped supplement (which contains no raw
movies or centroid trajectories). Task 4 must therefore record Arm V as
skipped-by-audit (this section), not as a null correlation. Inventing a
proxy (e.g. calcium autocorrelation) would not be a behaviour metric and
is explicitly not frozen here.

## Candidate 3 — Zenodo / DataCite / Europe PMC searches

Exact queries and hit counts (run 2026-12-21; endpoints as shown). Zenodo
unquoted multi-word queries are token-OR searches and return inflated
counts; quoted-phrase variants were therefore also run.

**Zenodo** — `https://zenodo.org/api/records?q=<q>&size=10`:

| Query | Hits | Screening outcome |
|---|---|---|
| `xenobot` | 9 | 1 software package, 3 preprints, 4 reports, 1 publication — no dataset. |
| `xenobot calcium` | 15,313 (token-OR) | Top hits software/clinical-calcium articles; not xenobot data. |
| `"xenobot calcium"` | 1 | One preprint (theoretical). |
| `"basal xenobot"` | 0 | — |
| `xenobot bioelectric` | 790 (token-OR) | Preprints/articles; no dataset. |
| `Xenopus organoid calcium time series` | 687,636 (token-OR) | Unrelated records; no xenobot corpus. |
| `xenobot electrophysiology` | 1,788 (token-OR) | Unrelated datasets/software; no xenobot corpus. |

**DataCite** — `https://api.datacite.org/dois?query=<q>`:

| Query | Hits | Screening outcome |
|---|---|---|
| `xenobot` | 26 | Reports, preprints, texts, and audiovisual performance videos (Loughborough); zero datasets. |
| `xenobot calcium` | 3 | Same theoretical preprint (×3 DOI versions). |
| `basal xenobot` | 3 | Same theoretical preprint. |
| `xenobot bioelectric` | 2 | Text items. |
| `Xenopus organoid calcium time series` | 0 | — |
| `xenobot electrophysiology` | 0 | — |

**Europe PMC** — `https://www.ebi.ac.uk/europepmc/webservices/rest/search?query=<q>&format=json`:

| Query | Hits | Screening outcome |
|---|---|---|
| `xenobot` | 26 | Only two primary-data papers with downloadable time-series supplements: Pai 2026 (PMC13885355) and Varley 2025 (PMC12520083) — candidates 1–2 above. Remaining hits are reviews/theory or transcriptomics (e.g. PMC12015265). |
| `"xenobot" AND calcium` | 10 | Same two papers head the list. |
| `basal xenobot` | 12 | Same two papers; rest reviews/theory/transcriptomics. |
| `xenobot AND bioelectric` | 10 | Same two papers; rest reviews/theory. |
| `xenobot AND electrophysiology` | 1 | Unrelated review. |

No search surfaced any additional bulk, labelled, long time-series corpus.
Candidate 3 therefore yields no qualifying corpus: (a) FAIL (no such
dataset found), (b) FAIL, (c) FAIL, (e) FAIL; (d) not applicable.

## Criteria summary

| Candidate | (a) bulk TS | (b) conditions/labels | (c) ≥10/cond or ≥20 labelled | (d) licence | (e) ≥500 frames | Qualifies |
|---|---|---|---|---|---|---|
| 1. Pai et al. 2026 supplement | FAIL | FAIL | FAIL | PASS | FAIL | **No** |
| 2. Varley et al. 2025 supplement | PASS | FAIL | FAIL | PASS | FAIL | **No** |
| 3. Zenodo/DataCite/Europe PMC searches | FAIL | FAIL | FAIL | n/a | FAIL | **No** |

## Decision (frozen rule applied)

No candidate meets all of (a)–(e). Per the pre-registered decision rule:

> **Arm S (synthetic benchmark) is the primary corpus for v5.** Task 2
> proceeds with the frozen generator order (BETSE pinned smoke first;
> automatically triggered toy FHN fallback on documented failure).

> **Arm V is not executable** — no per-bot behaviour metric exists in the
> Varley supplement/paper (evidence above). Task 4 records Arm V as
> skipped-by-audit with a pointer to this section.

No gate quantities were computed in this task, on any candidate, before
this decision was recorded.
