# Response to the Editor

**Manuscript title:** Model-Agnostic Adaptive Density Peak–Valley Refinement for Densely Planted Cabbage Point Cloud Instance Segmentation  
**Previous manuscript number:** COMPAG-D-26-10878  
**Date:** 1 December 2026

Dear Editor,

We thank you for the editorial assessment. We have not submitted a response-only rebuttal. Instead, we prepared a new manuscript and completed the requested fixed-cohort evaluation, same-plant trait comparison, controlled ablation, efficiency measurement, table regeneration, and figure revision. The previous manuscript number, **COMPAG-D-26-10878**, is stated in the cover letter and in this response. The final tests were run remotely at `min_peak_dist_m = 0.25 m` and `valley_depth_rel = 0.985`.

## Point-by-point response

### Comment 1 — Validation inconsistency

> The manuscript describes different test cohorts across its methods and results. A consistent map from test scenes to plants is needed to verify whether the reported segmentation gains come from the tested scenes and plants.

**Response**

We rebuilt the evaluation around one frozen cohort and one evaluation protocol.

- The complete dataset contains 23 scenes and 365 plants.
- The scene-level split is fixed as 13 training scenes / 203 plants, four validation scenes / 60 plants, and six test scenes / 102 plants.
- The six test scenes are cloudR2, cloudR5, cloudR9, cloudR12, cloudR14, and cloudR18.
- All 26 reported model/refinement configurations use the same six test scenes, the same 102-plant registry, the same annotations, and the same unified KNN-R instance-evaluation path.
- The final ADPV operating point is applied uniformly to the reported evaluation; parameter-grid diagnostics remain internal and are not presented as manuscript evidence.

We now provide a complete scene–plant–method–metric mapping containing:

- 26 configurations × 102 plants = **2,652 rows**;
- scene ID, plant ID, and GT instance ID;
- model, clustering method, and Base/ADPV configuration;
- matched status, predicted instance ID, and per-plant IoU;
- corresponding scene-level F1, instance mIoU, and count MAE.

We also report scene-level and plant-level gains explicitly. Under Watershed-3D, mean F1 across the four backbones increased from 0.4924 to 0.8629 (+0.3705). Under MeanShift, mean F1 increased from 0.8091 to 0.8699 (+0.0608). The highest ADPV F1 was 0.9094 for RandLA-Net + MeanShift, followed by 0.8989 for PointGroup + Watershed-3D and 0.8915 for RandLA-Net + Watershed-3D.

The scene-level analysis also identifies where refinement is not effective. For MeanShift, negative F1 changes occurred on cloudR9 and cloudR14 for PointGroup, cloudR2 and cloudR9 for PointNet2-RGB, cloudR9 for RandLA-Net, and cloudR9 for PointNeXt-L. These cases are reported rather than averaged away. Watershed-3D improved F1 in 6/6 scenes for PointGroup, PointNet2-RGB, and PointNeXt-L, and in 5/6 scenes with one tie and no negative scene for RandLA-Net. HDBSCAN improved in all six scenes for all four backbones.

**Supporting files**

- `revision_data/final_v6_ransac/main_unified_final_025_0985_20261129/scene_method_metrics.csv`
- `revision_data/final_v6_ransac/main_unified_final_025_0985_20261129/scene_plant_method_metrics.csv`
- `revision_data/final_v6_ransac/main_unified_final_025_0985_20261129/scene_gain_table.csv`
- `revision_data/final_v6_ransac/main_unified_final_025_0985_20261129/plant_gain_table.csv`
- `revision_data/splits/paper_split_v2.json`
- `revision_data/splits/test_plant_registry.csv`

### Comment 2 — Trait comparisons used different plant groups

> Trait comparisons use different plant groups before and after refinement. Comparisons using the same plants are needed to establish whether refinement improves trait estimates.

**Response**

We agree. The previous unpaired comparison has been removed. The revised analysis uses the identical `(scene_id, plant_id, gt_instance_id)` key on both sides.

A plant was included only when:

1. it was matched at IoU ≥ 0.5 under both Base and ADPV;
2. the four reported traits were valid under both methods;
3. the predicted and reference plant point sets contained sufficient points.

The pairing flow is:

| Model | GT plants | Base matched | ADPV matched | Paired plants |
|---|---:|---:|---:|---:|
| RandLA-Net | 102 | 50 | 87 | 50 |
| PointNet2-RGB | 102 | 45 | 89 | 45 |
| PointNeXt-L | 102 | 36 | 71 | 36 |
| PointGroup | 102 | 36 | 89 | 35 |

The 102-plant fixed registry defines the evaluation cohort; it is not the number of valid Base–ADPV pairs for each model. We report the actual paired sample sizes, inclusion/exclusion flow, mean paired difference, bootstrap 95% confidence interval, paired t-test, Wilcoxon test, Holm correction, and Cohen's dz.

The revised findings are:

- Crown-diameter error decreased significantly for all four backbones after Holm correction.
- Height error did not change significantly for any backbone.
- Volume error decreased significantly only for RandLA-Net after Holm correction.
- Compactness did not remain significant after Holm correction for any backbone.

We therefore no longer claim universal trait improvement or significant height deterioration.

**Supporting files**

- `revision_data/final_v6_ransac/paired_final_025_0985_20261129/pairing_flow.csv`
- `revision_data/final_v6_ransac/paired_final_025_0985_20261129/v6_paired_trait_deltas.csv`
- `revision_data/final_v6_ransac/paired_final_025_0985_20261129/v6_paired_trait_statistics.csv`

## Additional revisions requested in the editorial suggestions

### Fixed split and leakage control

The split is scene-level, not plant-level. A scene and all of its plants belong to only one split. The complete test registry and split manifest are included. The test scenes did not contribute to the validation-only selection of `0.25/0.985`. The corresponding two-stage audit is provided in `revision_data/final_v6_ransac/sequential_sampling_20261201/SEQUENTIAL_SAMPLING_AUDIT.json`.

### Overall, per-scene, and per-plant reporting

The revision reports overall metrics, 78 scene-level gain records, and 1,326 plant-level gain records. The 2,652-row mapping provides a direct route from test scene to plant ID, method, configuration, and metric. Newly matched plants, lost matches, and IoU changes on plants matched by both methods are included.

### Controlled ablation and fixed operating point

The three-state ablation reports Base, split-only, and split-plus-merge results on fixed validation and test scenes. PointGroup test F1 was 0.4045, 0.7986, and 0.8989, respectively. PointNeXt-L test F1 was 0.4527, 0.7154, and 0.7746. We also report that PointNeXt-L split-only had lower validation count MAE than full ADPV (1.25 vs 2.25), despite full ADPV having higher F1 (0.7751 vs 0.6649). The merged result is therefore not described as monotonically better in every metric.

The manuscript reports only the final fixed ADPV operating point. `0.25/0.985` was selected on the four validation scenes by the prespecified pooled mean instance F1 across PointNeXt-L and PointGroup. It is not claimed to be a per-model or per-metric optimum; test scenes did not contribute to parameter selection. Full parameter-grid diagnostics and sampling-rate curves remain internal engineering audit artifacts.

### Efficiency

Efficiency was remeasured on the same six fixed test scenes with the complete ADPV path, including KNN-R. On the measured NVIDIA GB10 system, the ADPV increment was 158.8–207.6 ms per scene, corresponding to 5.52–12.46% of full-pipeline latency. Peak measured GPU memory ranged from 424 MB to 6,287 MB.

### HDBSCAN in the main comparison

HDBSCAN was included in the same main comparison on the same six test scenes and 102-plant registry. Its F1 was 0.0278–0.0581 without ADPV and 0.7757–0.8450 with ADPV. The complete main comparison contains 26 configurations and a 2,652-row mapping. We interpret this result as repair of a severe under-segmentation baseline failure, not as universal superiority.

### Figure and table revisions

- Figure 6 now uses fixed test scenes and identifies scene IDs, cluster IDs, and plant IDs. It contains K1 (cloudR12), K2 (cloudR2), and K3 (cloudR14).
- Supplementary Figure Sx shows the complete cloudR12, cloudR2, and cloudR14 scenes and marks the same K1, K2, and K3 adhesion clusters used in Figure 6.
- Figure 7 reports same-plant paired trait differences with 95% confidence intervals and Holm correction.
- Figure 8 remains exploratory cross-crop evidence on maize and rapeseed and is not used as fixed-cohort generalization evidence.
- Figure 9 reports fixed-cohort efficiency with the complete ADPV path.
- Tables 2–4 and 6 and the supplementary mapping/gain tables were regenerated from the unified evaluation; parameter-grid diagnostics remain outside the manuscript table sequence. Table 3 now explicitly states that the paired sample is the same-plant subset with n = 35–50 per model, not 102 pairs.

### Cover letter and new-submission statement

The cover letter states the previous manuscript number `COMPAG-D-26-10878` and summarizes the changes made in response to both editorial concerns. The submission is a new manuscript, not a response-only rebuttal.

## Summary of the main changes

1. One fixed six-scene, 102-plant test cohort is used for all 26 configurations.
2. A complete 2,652-row scene–plant–method–metric mapping is provided.
3. Scene-level and plant-level gains, including negative cases, are reported explicitly.
4. Trait comparisons use identical plants before and after refinement.
5. The manuscript reports paired differences, confidence intervals, statistical tests, sample sizes, and inclusion/exclusion criteria.
6. Conclusions are narrowed to the evaluated cohort, backbones, scenes, and traits.
7. The final ADPV operating point is reported with its validation-only selection criterion and without presenting internal parameter-grid diagnostics as manuscript evidence.

We hope that the revised manuscript and supporting materials address the editorial concerns directly and provide the requested level of traceability.

Sincerely,

The Authors
