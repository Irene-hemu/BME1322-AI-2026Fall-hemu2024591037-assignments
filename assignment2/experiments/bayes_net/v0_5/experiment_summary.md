# V0.5 Experiment Summary

## Final model

- 12 hand-designed features: `endpoint_bottom_share`, `vertical_runs_middle`,
  `endpoint_mean_y`, `left_vertical_coverage`, `waist_ratio`,
  `lower_right_bulge`, `upper_left_bulge`, `horizontal_runs_bottom`,
  `upper_horizontal_gradient_share`, `largest_hole_centroid_y`,
  `upper_right_slope`, `lower_left_bulge`.
- Six hand-designed edges:
  `largest_hole_centroid_y → endpoint_bottom_share`,
  `upper_left_bulge → waist_ratio`,
  `left_vertical_coverage → lower_right_bulge`,
  `left_vertical_coverage → horizontal_runs_bottom`,
  `vertical_runs_middle → largest_hole_centroid_y`,
  `waist_ratio → lower_left_bulge`.
- FI-MDL 2–5 states, T=64, Laplace alpha=1.0, backoff=0.
- No pgmpy/bnlearn, no feature search, no structure search.

## Results

| Estimate | Accuracy | Macro-F1 | Log Loss |
|---|---:|---:|---:|
| V0.4 fixed-config OOF | 0.9157 | 0.9149 | 0.2872 |
| V0.5 D0 (no edges) OOF | 0.9246 | — | 0.2978 |
| **V0.5 fixed-config OOF** | **0.9321** | **0.9317** | **0.2396** |
| **V0.5 official test** | **0.9396** | **0.9389** | **0.2051** |

- V0.5 test vs V0.4: +1.54 accuracy, +1.55 macro-F1, log loss 0.2459 → 0.2051.
- Test errors: 758 → 604.
- 3↔5: 133 → 76; 4↔9: 60 → 51; 8↔9: 42 → 28.
- Regressions: 6→0 7 → 22, 9→7 15 → 23, 7→4 8 → 17.
- McNemar (54k OOF vs V0.4): 2,264 fixed, 1,374 broken, χ²=217.24.

## Why the DAG edges are hand-designed

Each edge is a semantic statement about how the measurements depend after
conditioning on the class:

| Edge | Semantic reason |
|---|---|
| `largest_hole_centroid_y → endpoint_bottom_share` | A high loop (9) implies a lower tail; a middle/small hole (4) implies free bottom strokes. |
| `upper_left_bulge → waist_ratio` | The upper-left contour of 3 versus 5 changes the expected middle-band width. |
| `left_vertical_coverage → lower_right_bulge` | A continuous left stroke (0/6/8) constrains the lower-right contour differently from an open left side (3/5/7). |
| `left_vertical_coverage → horizontal_runs_bottom` | Left-side continuity changes how many foreground runs a bottom scan crosses. |
| `vertical_runs_middle → largest_hole_centroid_y` | Central vertical continuity determines whether an upper-half loop can close. |
| `waist_ratio → lower_left_bulge` | The waist narrowing of 3 versus 5 changes the lower-left boundary. |

CMI on training folds is reported in
`bayes_net/v0_5/02_dag_semantics/edge_semantics.csv` as supporting evidence
only, not used to choose edges.

## Record

| Path | Content |
|---|---|
| `bayes_net/v0_5/V0_5_stage_report.md` | Full research narrative |
| `bayes_net/v0_5/01_feature_diagnostics/` | 61-feature pool, MI, single-feature NB, redundancy, pair AUC |
| `bayes_net/v0_5/02_dag_semantics/` | Semantic edge table, CMI support, fixed-config OOF, D0 ablation |
| `bayes_net/v0_5/03_final_model/` | Frozen config, OOF, error analysis |
| `bayes_net/v0_5/04_official_test/` | One-shot test, confusion, per-class metrics, CPT audit |

## Protocol

- Fixed 54,000-image development subset, three-fold OOF, seed 2024591037.
- Features, DAG, and smoothing fixed before evaluation.
- MDL cut points and CPTs fitted only on training folds.
- Official 10,000-image test read once after `frozen_before_official_test`.
