# Lag sweep diagnostic (v2 Task 1)

Source: Varley, Pai, Grasso, Lunshof, Levin & Bongard (2025), Identification of brain-like complex information architectures in embryonic tissue of Xenopus laevis organoids, Communicative & Integrative Biology. DOI 10.1080/19420889.2025.2568307 (PMC12520083). Raw series in gitignored `data/raw/`; this doc holds only derived aggregates. CC BY-NC.

Method: per recording, bands from pooled tertiles of the full trace; lag-τ kernel = row-normalised pooled `transition_counts(bands, lag=τ)`. Split-half = same bot, first vs second half of frames (bands cut in half, shared thresholds), L1 `kernel_distance` between the two half-kernels. Cross-bot = all pairwise L1 distances between bots at that τ. Mean diagonal = mean over bots of the mean of the 3 kernel diagonal entries (persistence).

Bots: 28 recordings (01..32, gaps are missing series numbers).

## Per-τ summary

| τ | mean diagonal | cross-bot median | split-half median | ratio (cross/split) | G1 (≥2×) |
|---|---|---|---|---|---|
| 1 | 0.8682 | 0.0867 | 0.0690 | 1.26 | no |
| 2 | 0.7402 | 0.1601 | 0.1342 | 1.19 | no |
| 5 | 0.5472 | 0.2426 | 0.2554 | 0.95 | no |
| 10 | 0.4557 | 0.2399 | 0.3191 | 0.75 | no |
| 20 | 0.3957 | 0.2226 | 0.3527 | 0.63 | no |
| 40 | 0.3566 | 0.2152 | 0.3706 | 0.58 | no |

**Gate G1 fails at every tau**: no tau satisfies median cross-bot distance >= 2x median split-half distance, so mode-A fingerprints at these lags are indistinguishable from within-bot noise. Per the plan, skip to Task 2 with collective mode as primary (not optional), and record that change here.

## τ = 1

| distribution | n | median | mean | min | q25 | q75 | max |
|---|---|---|---|---|---|---|---|
| cross-bot | 378 | 0.0867 | 0.1138 | 0.0114 | 0.0558 | 0.1544 | 0.4317 |
| split-half (within-bot) | 28 | 0.0690 | 0.0821 | 0.0302 | 0.0564 | 0.0979 | 0.1820 |

## τ = 2

| distribution | n | median | mean | min | q25 | q75 | max |
|---|---|---|---|---|---|---|---|
| cross-bot | 378 | 0.1601 | 0.2092 | 0.0235 | 0.1031 | 0.3016 | 0.7681 |
| split-half (within-bot) | 28 | 0.1342 | 0.1610 | 0.0607 | 0.1040 | 0.1826 | 0.3556 |

## τ = 5

| distribution | n | median | mean | min | q25 | q75 | max |
|---|---|---|---|---|---|---|---|
| cross-bot | 378 | 0.2426 | 0.3077 | 0.0236 | 0.1495 | 0.4309 | 1.0102 |
| split-half (within-bot) | 28 | 0.2554 | 0.2781 | 0.1021 | 0.1899 | 0.3198 | 0.6047 |

## τ = 10

| distribution | n | median | mean | min | q25 | q75 | max |
|---|---|---|---|---|---|---|---|
| cross-bot | 378 | 0.2399 | 0.3074 | 0.0396 | 0.1501 | 0.4169 | 0.9530 |
| split-half (within-bot) | 28 | 0.3191 | 0.3291 | 0.1010 | 0.2107 | 0.3680 | 0.7030 |

## τ = 20

| distribution | n | median | mean | min | q25 | q75 | max |
|---|---|---|---|---|---|---|---|
| cross-bot | 378 | 0.2226 | 0.2932 | 0.0216 | 0.1422 | 0.3811 | 0.9687 |
| split-half (within-bot) | 28 | 0.3527 | 0.3784 | 0.0932 | 0.2475 | 0.4500 | 0.7917 |

## τ = 40

| distribution | n | median | mean | min | q25 | q75 | max |
|---|---|---|---|---|---|---|---|
| cross-bot | 378 | 0.2152 | 0.2689 | 0.0460 | 0.1561 | 0.3290 | 0.8590 |
| split-half (within-bot) | 28 | 0.3706 | 0.4090 | 0.0920 | 0.2165 | 0.4780 | 1.1718 |

## Per-bot split-half distances

| series | τ=1 | τ=2 | τ=5 | τ=10 | τ=20 | τ=40 |
|---|---|---|---|---|---|---|
| 01 | 0.0509 | 0.1023 | 0.1861 | 0.2361 | 0.2512 | 0.1433 |
| 02 | 0.0394 | 0.0778 | 0.1112 | 0.2021 | 0.2365 | 0.2480 |
| 03 | 0.0582 | 0.1105 | 0.1712 | 0.2033 | 0.2545 | 0.1423 |
| 04 | 0.0674 | 0.1294 | 0.2153 | 0.3212 | 0.5072 | 0.8773 |
| 05 | 0.1204 | 0.2463 | 0.4091 | 0.4637 | 0.4622 | 0.4324 |
| 06 | 0.0454 | 0.0947 | 0.1681 | 0.2171 | 0.3450 | 0.6495 |
| 07 | 0.0606 | 0.1224 | 0.1948 | 0.1805 | 0.1842 | 0.1468 |
| 08 | 0.0974 | 0.1969 | 0.3311 | 0.3909 | 0.3838 | 0.2268 |
| 09 | 0.0652 | 0.1262 | 0.2684 | 0.3281 | 0.3641 | 0.1855 |
| 10 | 0.1780 | 0.3516 | 0.5808 | 0.6276 | 0.7352 | 0.6804 |
| 11 | 0.0781 | 0.1497 | 0.2470 | 0.3170 | 0.3809 | 0.3882 |
| 12 | 0.0993 | 0.1533 | 0.2639 | 0.3234 | 0.3574 | 0.3530 |
| 13 | 0.0866 | 0.1776 | 0.2938 | 0.3306 | 0.3681 | 0.3994 |
| 14 | 0.1410 | 0.2733 | 0.4372 | 0.5055 | 0.5703 | 0.6147 |
| 16 | 0.0302 | 0.0607 | 0.1021 | 0.1010 | 0.0932 | 0.0920 |
| 17 | 0.0686 | 0.1170 | 0.2221 | 0.1908 | 0.0950 | 0.1019 |
| 18 | 0.0693 | 0.1389 | 0.2380 | 0.3049 | 0.3481 | 0.4002 |
| 19 | 0.0334 | 0.0905 | 0.2725 | 0.3135 | 0.3288 | 0.2777 |
| 20 | 0.1631 | 0.3335 | 0.5544 | 0.6026 | 0.6055 | 0.8013 |
| 21 | 0.1820 | 0.3556 | 0.6047 | 0.7030 | 0.7917 | 0.8625 |
| 22 | 0.0485 | 0.0948 | 0.1818 | 0.2051 | 0.2064 | 0.3106 |
| 24 | 0.0745 | 0.1495 | 0.2701 | 0.3464 | 0.4460 | 0.4243 |
| 26 | 0.1101 | 0.2155 | 0.3890 | 0.5146 | 0.7392 | 1.1718 |
| 27 | 0.0627 | 0.1207 | 0.1953 | 0.2281 | 0.3200 | 0.2827 |
| 29 | 0.0409 | 0.0802 | 0.1911 | 0.2126 | 0.2327 | 0.3897 |
| 30 | 0.0607 | 0.1045 | 0.1022 | 0.1546 | 0.2123 | 0.1809 |
| 31 | 0.0778 | 0.1571 | 0.2687 | 0.3293 | 0.4308 | 0.4013 |
| 32 | 0.0882 | 0.1779 | 0.3160 | 0.3603 | 0.3454 | 0.2663 |
