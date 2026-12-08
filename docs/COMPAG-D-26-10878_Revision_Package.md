# COMPAG-D-26-10878 Revision Package

**Status:** final experiment package ready for journal-format typesetting  
**Date:** 2026-12-01  
**Previous manuscript number:** COMPAG-D-26-10878  
**Final ADPV setting:** `0.25 m / 0.985`

## 1. Submission documents

- `docs/COMPAG-D-26-10878_Revised_Manuscript_Text.md`
- `docs/COMPAG-D-26-10878_Revised_Manuscript_Text.docx`
- `docs/COMPAG-D-26-10878_Cover_Letter.md`
- `docs/COMPAG-D-26-10878_Cover_Letter.docx`
- `docs/COMPAG-D-26-10878_Response_to_Editor.md`
- `docs/COMPAG-D-26-10878_Response_to_Editor.docx`
- `docs/COMPAG-D-26-10878_Response_to_Editor_CN.md`
- `docs/COMPAG-D-26-10878_Response_to_Editor_CN.docx`
- `docs/COMPAG-D-26-10878_Fixed_Cohort_Results_CN.docx`
- `docs/COMPAG-D-26-10878_FINAL_AUDIT_20261129.md`
- `docs/COMPAG-D-26-10878_Figure_Audit.md`
- `docs/COMPAG-D-26-10878_Parameter_Selection_CN.md`

## 2. Final manuscript tables and internal audit tables

Directory: `revision_data/final_v6_ransac/manuscript_tables_final_20261129/`

- Table 2: fixed-cohort main results (26 configurations).
- Table 3: same-plant paired trait changes (n = 35–50 per model).
- Table 4: three-state controlled ablation.
- Table 6: fixed-cohort efficiency on NVIDIA GB10.
- Table S: HDBSCAN supplementary results.
- CSV and TeX versions are provided for each manuscript table.

Internal-only parameter audit:

- 25 parameter pairs at 100% native density on four validation scenes and two backbones.
- 128 full-pipeline records after freezing `0.25/0.985`: eight 100% reference records and 120 lower-rate records.
- Nested sampling at 100%, 50%, 10%, and 5%; no test scene contributes to selection.

## 3. Final figures and internal diagnostics

Directory: `revision_data/final_v6_ransac/figures/`

- `fig6_main_final_025_0985_20261129.png/pdf`
- `fig6_full_scene_annotation_final_025_0985_20261129.png/pdf` (Supplementary Figure Sx)
- `fig7_paired_trait_delta.png/pdf`
- `fig10_efficiency_fixed_test_20261129.png/pdf`
- `figS_paired_trait_identity.png/pdf`

Internal diagnostics in `revision_data/final_v6_ransac/sequential_sampling_20261201/`:

- `stage1_100pct_selection_heatmap.png/pdf`
- `stage2_frozen_parameter_sampling_curves.png/pdf`
- `stage2_proxy_sampling_curve.png/pdf`

Figure 8 in the manuscript is the exploratory maize/rapeseed cross-crop figure and is not fixed-cohort quantitative evidence. Figure 9 is the fixed-cohort efficiency figure. Parameter diagnostics are not part of the manuscript figure sequence.

## 4. Core result files

Directory: `revision_data/final_v6_ransac/`

- `main_unified_final_025_0985_20261129/scene_method_metrics.csv` — 156 scene-level rows.
- `main_unified_final_025_0985_20261129/scene_plant_method_metrics.csv` — 2,652 mapping rows.
- `main_unified_final_025_0985_20261129/scene_gain_table.csv` — 78 scene-gain rows.
- `main_unified_final_025_0985_20261129/plant_gain_table.csv` — 1,326 plant-gain rows.
- `hdbscan_final_025_0985_20261129/scene_plant_method_metrics.csv` — 816 HDBSCAN mapping rows.
- `paired_final_025_0985_20261129/v6_paired_trait_statistics.csv`.
- `paired_final_025_0985_20261129/pairing_flow.csv`.
- `ablation_final_025_0985_20261129/ablation_summary.csv`.
- `efficiency_final_025_0985_20261129/efficiency_summary.csv`.
- `sequential_sampling_20261201/stage1_100pct_25pairs.csv`.
- `sequential_sampling_20261201/stage1_100pct_scene_metrics.csv`.
- `sequential_sampling_20261201/selected_parameters.json`.
- `sequential_sampling_20261201/stage2_end2end_by_rate_pooled.csv`.
- `sequential_sampling_20261201/stage2_proxy_by_rate.csv`.
- `sequential_sampling_20261201/SEQUENTIAL_SAMPLING_AUDIT.json`.
- `Fig6_final_selection_20261129.csv`.
- `fig6_full_scene_final_20261129/ANNOTATION_MANIFEST.csv` and `CROP_WINDOWS.csv`.
- `configs/final_025_0985/FINAL_CONFIG_MANIFEST.csv` — 32 normalized configurations, all frozen at `0.25/0.985`.
- `configs/final_025_0985/manifest_main_18.json`.

## 5. Split and leakage files

- `revision_data/splits/paper_split_v2.json`
- `revision_data/splits/test_plant_registry.csv`

The split is scene-level: 13 training scenes / 203 plants; four validation scenes / 60 plants; six test scenes / 102 plants. No scene crosses splits. Test scenes are cloudR2, cloudR5, cloudR9, cloudR12, cloudR14, and cloudR18.

## 6. Evidence status

- All 26 main configurations use the same test scenes and 102-plant registry.
- The fixed-test main results, HDBSCAN, paired traits, ablation, efficiency, and figures were rerun under the frozen `0.25/0.985` setting.
- The operating point was selected only on four validation scenes by the prespecified pooled mean instance F1 across PointNeXt-L and PointGroup; it is not claimed as a per-model or per-metric optimum.
- The sequential sampling audit passes 39 checks. Stage 2 freezes the selected pair at every sampling rate.
- Trait comparisons use the same plants on both sides and report actual paired n = 50/45/36/35.
- MeanShift negative scenes and the Watershed RandLA-Net tie are retained.
- Figure 8 is limited to exploratory external cross-crop evidence; parameter-sensitivity artifacts are internal-only.
- No PLY cache or large intermediate point-cloud file should be included in the journal submission package.

## 7. Remaining manual work

1. Insert the final text and tables into the journal template.
2. Check figure/table numbering against the submitted manuscript.
3. Confirm author metadata, funding, conflicts, and data-availability statements.
4. Rebuild the final PDF and re-check all panels, scales, and captions.
5. Ensure the cover letter states COMPAG-D-26-10878 and summarizes both editorial points.
