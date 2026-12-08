> **状态说明：** 本文件是 2026-11-04 的地面滤波与语义分割诊断记录。后续最终实验已统一使用 RANSAC 非地面点云，相关结论已落实到固定队列重跑；本文件仅用于追溯问题来源。

# Ground removal vs semantic segmentation diagnosis

## Setup

Three fixed test scenes were compared:

- DTM grid configuration used by the final Watershed-3D experiments:
  - `max_above_ground = 0.01 m`
  - `below_margin = 0.03 m`
  - `cell_size = 0.06 m`
- Old/default RANSAC configuration:
  - `remove_thresh = 0.025 m`
  - `ransac_thresh = 0.015 m`

For each scene, low points were counted as non-ground points within 20/50/100 mm of the nearest retained ground point. This is a diagnostic proxy, not a canopy-height measurement.

## DTM vs RANSAC

| Scene | DTM non-ground | RANSAC non-ground | DTM low ≤50 mm | RANSAC low ≤50 mm |
|---|---:|---:|---:|---:|
| cloudR12 | 373,292 | 397,653 | 47,686 | 15,529 |
| cloudR14 | 188,286 | 185,103 | 20,788 | 16,389 |
| cloudR18 | 108,050 | 103,530 | 13,877 | 11,069 |

The DTM configuration is particularly worse on `cloudR12`, where it leaves about three times as many near-ground points as RANSAC.

## Semantic response to low points

RandLA-Net semantic-mask counts below 50 mm:

| Scene | DTM semantic low | RANSAC semantic low |
|---|---:|---:|
| cloudR12 | 37,134 | 11,793 |
| cloudR14 | 15,556 | 14,780 |
| cloudR18 | 5,254 | 7,390 |

PointGroup semantic-mask counts below 50 mm:

| Scene | DTM semantic low | RANSAC semantic low |
|---|---:|---:|
| cloudR12 | 21,696 | 1,963 |
| cloudR14 | 8,369 | 10,147 |
| cloudR18 | 3,448 | 5,531 |

Under DTM, most retained near-ground points are classified as cabbage. For `cloudR12`/RandLA-Net, 36,000 of the DTM low points also receive a positive predicted instance ID.

## Conclusion

This is not a single-cause problem.

1. **Ground filtering is a major contributor.** The final Watershed-3D configurations use DTM, while the old pipeline used RANSAC. DTM leaves substantially more near-ground points, especially on `cloudR12`.
2. **Semantic segmentation is also not clean.** Even under RANSAC, the semantic model labels many near-ground points as cabbage; it does not reject all residual soil/weed points.
3. **Cross-method preprocessing is currently inconsistent.** Watershed-3D and native PointGroup use DTM, while MeanShift uses RANSAC. Cross-clustering comparisons can therefore be confounded by different ground removal.

## Recommended action

Before submitting the final manuscript:

1. Choose one ground-removal setting for all methods, preferably after validation-set comparison of RANSAC and DTM.
2. Given the evidence and the user’s prior clean files, RANSAC is the safer default.
3. Re-run segmentation evaluation for all methods with the same ground-removal setting and regenerate tables, figures and PLY files.
4. If DTM is retained, tune the DTM threshold and add a post-semantic near-ground rejection step, but do not select this on the test set.
5. Treat near-ground visual false positives as semantic hard negatives in any future retraining.

The current PLY files should be considered provisional until the ground-removal setting is frozen.
