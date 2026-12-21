# v2 neighbourhoods validation (Task 4, Gate G3)

Source: Varley, Pai, Grasso, Lunshof, Levin & Bongard (2025), Identification of brain-like complex information architectures in embryonic tissue of Xenopus laevis organoids, Communicative & Integrative Biology. DOI 10.1080/19420889.2025.2568307 (PMC12520083). Raw series in gitignored `data/raw/`; this doc holds only derived aggregates. CC BY-NC.

## Method

- Features: invariant collective features (`frame_features`, Task 2 definition order), standardised per bot over the full recording; k-means microstates k=4, seed=0 (Task 3). Feature mode: invariant (Gate G2 decision).
- Kernels: `microstate_kernel` at tau=5 and 2*tau=10 frames. Macrostates: spectral lumping of P(tau) into n_macro=2 (top nontrivial right eigenvector, seeded k-means in the embedding).
- CK error: ||P(tau)^2 - P(2tau)||_inf (max absolute row sum). Reported at microstate level and coarse-grained to the macrostate lumping of P(tau), each kernel lumped with its own stationary distribution; the gate uses the macro (coarse-grained) version per the Task 4 interface, with the micro value shown for transparency.
- Split-half macro ARI: chronological halves through the full pipeline separately; each half's frames assigned via the other half's microstate centroids and macrostate map; ARI (direct combinatorial implementation) between the two macrostate labellings of the same frames, both directions averaged.
- Implied timescales: -tau/ln|lambda_i| in frames for the two leading nontrivial eigenvalues of P(tau) (t2, t3).
- Chosen tau rationale: Gate G1 met its 2x criterion at no lag (docs/analysis-lag-sweep.md); tau=5 is the smallest lag in the plan diagnostic's peak cross-bot window (5-10), avoiding lag-1 autocorrelation dominance while 2*tau stays estimable on the shortest recording. Parameters were fixed before this run from Tasks 1-3 evidence, not tuned on these results.

## Gate G3 verdict

**Gate G3 FAILS**: only 2 of 28 bots (majority >= 15 required) satisfy both macro CK < 0.15 and split-half macro ARI >= 0.6 at tau=5. Per the plan this is a negative result: stop here, record it in the README, and do not build the Task 5/6 v2 datasets or UI. These numbers are reported as computed; no thresholds were tuned to pass.

- Bots satisfying both criteria (macro CK < 0.15 AND ARI >= 0.6): 2/28 (majority >= 15).
- Bots with macro CK < 0.15: 11/28; micro CK < 0.15: 0/28; ARI >= 0.6: 2/28.
- Medians over bots: macro CK 0.1412, micro CK 0.4271, split-half macro ARI 0.0595.

## Per-bot results

| series | frames | CK micro | CK macro | split-half ARI (mean; A->B/B->A) | t2 | t3 | macro sizes | both pass |
|---|---|---|---|---|---|---|---|---|
| 01 | 288 | 0.2552 | 0.2007 | 0.4113 (0.5594/0.2632) | 3.2273 | 2.3482 | 3/1 | no |
| 02 | 288 | 0.6525 | 0.2468 | -0.0208 (0.0000/-0.0416) | 8.3586 | 5.4961 | 3/1 | no |
| 03 | 237 | 0.3328 | 0.0751 | 0.0843 (0.0427/0.1259) | 4.1486 | 1.1418 | 3/1 | no |
| 04 | 267 | — | — | — | — | — | — | no (ValueError: macrostate 1 has zero stationary mass) |
| 05 | 288 | — | — | — | — | — | — | no (ValueError: state(s) [1] have no outgoing lag=5 pairs (occur only in the last 5 frame(s))) |
| 06 | 225 | 0.6100 | 0.0280 | 0.0406 (0.0028/0.0784) | 29.8559 | 1.8756 | 2/2 | no |
| 07 | 270 | — | — | — | — | — | — | no (ValueError: macrostate 1 has zero stationary mass) |
| 08 | 288 | 1.6863 | 0.4529 | 0.1071 (0.0000/0.2141) | 8.0261 | 4.5593 | 2/2 | no |
| 09 | 273 | 0.3775 | 0.1187 | 0.9067 (0.8135/1.0000) | 13.1697 | 10.4212 | 3/1 | yes |
| 10 | 288 | — | — | — | — | — | — | no (ValueError: state(s) [2] have no outgoing lag=5 pairs (occur only in the last 5 frame(s))) |
| 11 | 273 | 0.2113 | 0.0222 | 0.0149 (0.0373/-0.0075) | 8.5394 | 3.3634 | 3/1 | no |
| 12 | 273 | — | — | — | — | — | — | no (ValueError: macrostate 1 has zero stationary mass) |
| 13 | 261 | 0.3262 | 0.3379 | 0.0417 (0.0834/0.0000) | 10.3067 | 4.6135 | 3/1 | no |
| 14 | 276 | — | — | — | — | — | — | no (ValueError: macrostate 0 has zero stationary mass) |
| 16 | 288 | 0.3383 | 0.1523 | -0.0130 (0.0000/-0.0259) | 5.9704 | 2.8037 | 3/1 | no |
| 17 | 288 | 0.4067 | 0.2453 | 0.0900 (-0.0078/0.1879) | 4.6919 | 3.1042 | 3/1 | no |
| 18 | 243 | 0.3863 | 0.0238 | 0.0595 (0.0000/0.1190) | 8.7583 | 3.6487 | 3/1 | no |
| 19 | 261 | 0.2799 | 0.0329 | -0.0987 (-0.1016/-0.0958) | 8.7640 | 3.6108 | 2/2 | no |
| 20 | 156 | 0.4454 | 0.1007 | 0.6322 (0.2644/1.0000) | 21.9770 | 5.4001 | 3/1 | yes |
| 21 | 279 | 0.4622 | 0.2389 | -0.0320 (-0.0639/0.0000) | 19.9368 | 6.1910 | 3/1 | no |
| 22 | 288 | 0.4271 | 0.0189 | 0.1557 (0.0402/0.2712) | 3.8296 | 2.3316 | 2/2 | no |
| 24 | 288 | 0.2229 | 0.1315 | -0.0064 (-0.0074/-0.0054) | 11.0171 | 4.6522 | 1/3 | no |
| 26 | 288 | — | — | — | — | — | — | no (ValueError: macrostate 1 has zero stationary mass) |
| 27 | 288 | 0.5053 | 0.1017 | 0.1492 (0.1741/0.1242) | 2.3369 | 1.9509 | 3/1 | no |
| 29 | 288 | 0.4489 | 0.3154 | 0.2666 (0.1601/0.3730) | 5.6701 | 2.2483 | 3/1 | no |
| 30 | 288 | 0.5304 | 0.1412 | 0.0157 (0.0314/0.0000) | 2.0125 | 1.8915 | 1/3 | no |
| 31 | 288 | 0.5017 | 0.5310 | 0.1374 (0.2747/0.0000) | 8.3150 | 4.1349 | 1/3 | no |
| 32 | 288 | 1.1209 | 0.1803 | 0.0000 (0.0000/0.0000) | 7.9444 | 3.1432 | 3/1 | no |

Gate G3 rule: majority (>= 15 of 28) of bots with macro CK < 0.15 at tau=5 AND split-half macro ARI >= 0.6. Outcome: FAIL (2/28 bots satisfy both).
