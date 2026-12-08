# Cover Letter — New Submission

**Manuscript title:** Model-Agnostic Adaptive Density Peak–Valley Refinement for Densely Planted Cabbage Point Cloud Instance Segmentation

**Previous manuscript number:** COMPAG-D-26-10878

**Date:** 1 December 2026

Dear Editor,

We are submitting a new manuscript, not a response-only rebuttal. The previous manuscript number is **COMPAG-D-26-10878**. In response to the editorial assessment, we rebuilt the segmentation, ablation, trait, and efficiency experiments around one frozen test cohort and revised the manuscript, figures, tables, and supporting material accordingly. The points below summarize the changes made for the two editorial concerns and the additional checks requested in the new-submission instructions.

## 1. Consistent test cohort and scene-to-plant mapping

We fixed the dataset split at the scene level:

- 23 scenes / 365 plants in total;
- 13 training scenes / 203 plants;
- four validation scenes / 60 plants;
- six test scenes / 102 plants.

All 26 reported model/refinement configurations use the same six test scenes, the same 102 reference plants, the same annotation registry, and the same upstream inference and KNN-R instance-evaluation path. The test scenes are cloudR2, cloudR5, cloudR9, cloudR12, cloudR14, and cloudR18. Hyperparameters and checkpoints were selected using training and validation data only; the test set was reserved for final evaluation.

To make the segmentation gains auditable, we now provide:

- a complete scene-to-plant-to-method-to-metric mapping (26 configurations × 102 plants = **2,652 rows**);
- per-plant audit of newly matched plants, lost matches, and IoU change on plants matched by both methods;
- scene-level metrics for all 26 configurations;
- per-scene ΔF1, Δinstance mIoU, and ΔMAE relative to the paired Base configuration;
- the 102-plant registry and fixed split manifest.

Under Watershed-3D, the four-model mean ADPV F1 increased from 0.4924 to 0.8629 (+0.3705). Under MeanShift, it increased from 0.8091 to 0.8699 (+0.0608). The highest ADPV F1 was 0.9094 for RandLA-Net with MeanShift, followed by 0.8989 for PointGroup with Watershed-3D and 0.8915 for RandLA-Net with Watershed-3D. HDBSCAN was also included in the same main comparison: its F1 was 0.0278–0.0581 without ADPV and 0.7757–0.8450 with ADPV. The final main table therefore contains 26 configurations. Scene-level results were uniformly non-negative for Watershed-3D and PointGroup native; HDBSCAN improved in all six scenes for all four backbones. MeanShift showed negative F1 changes in specific scenes (cloudR2, cloudR9, or cloudR14 depending on the backbone), and these cases are reported explicitly.

## 2. Same-plant paired trait comparison

The previous trait comparison used different plant groups before and after refinement. We replaced it with a paired analysis using identical `(scene_id, plant_id, gt_instance_id)` observations on both sides. All four backbones were rerun through the same instance-evaluation path.

The revised analysis:

- uses the same GT trait values for Base and ADPV errors;
- reports the paired sample size, mean difference, bootstrap 95% confidence interval, paired t-test, Wilcoxon test, Holm correction, and Cohen's dz;
- uses 50 paired plants for RandLA-Net, 45 for PointNet2-RGB, 36 for PointNeXt-L, and 35 for PointGroup;
- explicitly reports plants retained and excluded at the matching and trait-validity stages.

The 102-plant fixed registry defines the evaluation cohort, but the paired analysis is necessarily restricted to plants valid under both Base and ADPV. The revised results are interpreted within these paired subsets. Crown-diameter error decreased significantly for all four backbones after Holm correction (-5.292, -4.182, -5.124, and -4.881 cm for RandLA-Net, PointNet2-RGB, PointNeXt-L, and PointGroup, respectively). Volume error decreased significantly only for RandLA-Net; height error did not change significantly for any backbone; and compactness did not remain significant after Holm correction for any backbone. We therefore no longer claim universal trait improvement or significant height deterioration.

## 3. Controlled ablation and fixed operating point

We reran the controlled Base, split-only, and split-plus-merge ablation on the fixed validation and test scenes using the final mixed-checkpoint protocol and the corrected KNN-R evaluation path. For PointNeXt-L, test F1 changed from 0.4527 (Base) to 0.7154 (split only) and 0.7746 (split plus merge). For PointGroup, the corresponding values were 0.4045, 0.7986, and 0.8989. On the validation scenes, PointNeXt-L split-only had lower count MAE than full ADPV (1.25 vs 2.25), although full ADPV had higher F1 (0.7751 vs 0.6649); this non-monotonic result is reported rather than hidden.

The ADPV operating point was fixed at `0.25/0.985` for the final reported evaluations. It was selected only on the four validation scenes using the prespecified pooled mean instance F1 across PointNeXt-L and PointGroup. This pair is not claimed to be a per-model or per-metric optimum. The test scenes did not contribute to parameter selection, and parameter-sensitivity figures remain internal engineering audit artifacts.

## 4. Efficiency

Efficiency was remeasured on the same six fixed test scenes with the complete deployed ADPV path, including KNN-R. On the measured NVIDIA GB10 system, the ADPV increment was 158.8–207.6 ms per scene, corresponding to 5.52–12.46% of full-pipeline latency. Peak measured GPU memory ranged from 424 MB to 6,287 MB.

## 5. Manuscript changes

We have revised the Methods, Results, Discussion, and Conclusion to:

- describe the fixed scene-level split and leakage controls;
- replace the old unpaired trait results and Figure 7;
- replace the efficiency figure with the fixed-cohort version;
- report per-scene heterogeneity rather than only cohort-level averages;
- align the abstract, main table, paired-trait table, ablation table, efficiency table, figures, and conclusions with the unified evaluation;
- state the validation-only basis and limited scope of the selected ADPV operating point;
- remove claims that all metrics improve consistently or that the method generalizes broadly beyond the evaluated cohort.

The revised supporting material includes the complete scene–plant–method–metric mapping, per-scene and per-plant gain tables, the 102-plant registry, the fixed split manifest, and reproducible figure/table files. Figure 8 is retained only as exploratory cross-crop evidence on maize and rapeseed and is not used as fixed-cohort generalization evidence. The whole-scene annotation is generated for the same K1 (cloudR12), K2 (cloudR2), and K3 (cloudR14) clusters and is provided as Supplementary Figure Sx.

We hope the revised manuscript now allows the segmentation and phenotypic gains to be checked at the scene, plant, configuration, and metric levels.

Sincerely,

The Authors
