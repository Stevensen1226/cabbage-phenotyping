> **历史版本（2026-11-11）**：本文件仅保留 v5 结果用于追溯。当前最终投稿请使用 `COMPAG-D-26-10878_Fixed_Cohort_Results_CN.md`、`COMPAG-D-26-10878_FINAL_AUDIT_20261129.md` 和 `revision_data/deliverables/COMPAG-D-26-10878_Submission_Package_20261129.zip`。

# COMPAG-D-26-10878 最终 v5 实验结果

> 冻结日期：2026-11-04  
> 数据口径：23 个场景 / 365 株；固定 13/4/6 划分（203/60/102 株）。  
> 测试场景：cloudR2、cloudR5、cloudR9、cloudR12、cloudR14、cloudR18。

本文件取代旧的 `COMPAG-D-26-10878_Fixed_Cohort_Results_CN.md` 中的配对性状统计。旧文件里的 `paired_trait_statistics_v4.csv` 来自较早的中间性状导出，不再作为论文结果源。

## 1. 本次重新冻结的内容

- 从最终 checkpoint 重新导出全部 18 个配置的 Base/ADPV 逐株性状。
- 使用同一 `(scene_id, plant_id, gt_instance_id)` 重新计算配对差值、bootstrap 95% CI、Wilcoxon 检验和 Holm 校正。
- 配对统计同时由逐株匹配表和独立原始性状导出两条路径计算，两者误差小于 5e-8。
- 对全部 18 个报告配置重新生成场景级 Base/ADPV 差值（108 行）。
- 完整导出 18 个配置 × 102 株的逐株映射（1836 行）。
- 在相同 6 个测试场景上重新测量 4 个 backbone 的 Base/ADPV 效率。

## 2. 固定测试集总体结果

| 模型 | 方法 | 配置 | P | R | F1 | mIoU | 实例覆盖 | 性状覆盖 | MAE-count |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| RandLA-Net | Watershed-3D | Base | 0.5721 | 0.4602 | 0.5056 | 0.6706 | 40.2% | 40.2% | 4.50 |
| RandLA-Net | Watershed-3D | ADPV | 0.7938 | 0.7906 | 0.7899 | 0.7100 | 78.4% | 78.4% | 1.17 |
| RandLA-Net | MeanShift | Base | 0.8627 | 0.7630 | 0.8065 | 0.6835 | 69.6% | 69.6% | 2.83 |
| RandLA-Net | MeanShift | ADPV | 0.8738 | 0.8635 | 0.8672 | 0.6841 | 81.4% | 81.4% | 1.00 |
| PointNet2-RGB | Watershed-3D | Base | 0.6417 | 0.4604 | 0.5345 | 0.7070 | 48.0% | 48.0% | 5.00 |
| PointNet2-RGB | Watershed-3D | ADPV | 0.9484 | 0.9458 | 0.9464 | 0.7492 | 90.2% | 90.2% | 0.67 |
| PointNet2-RGB | MeanShift | Base | 0.9068 | 0.7737 | 0.8315 | 0.7465 | 71.6% | 71.6% | 3.33 |
| PointNet2-RGB | MeanShift | ADPV | 0.8563 | 0.8505 | 0.8523 | 0.7630 | 86.3% | 86.3% | 1.00 |
| PointNeXt-L | Watershed-3D | Base | 0.5341 | 0.4171 | 0.4660 | 0.6488 | 37.3% | 37.3% | 4.83 |
| PointNeXt-L | Watershed-3D | ADPV | 0.7680 | 0.7786 | 0.7725 | 0.6850 | 73.5% | 73.5% | 1.00 |
| PointNeXt-L | MeanShift | Base | 0.7964 | 0.6923 | 0.7383 | 0.6986 | 59.8% | 59.8% | 3.33 |
| PointNeXt-L | MeanShift | ADPV | 0.8443 | 0.8207 | 0.8320 | 0.7027 | 74.5% | 74.5% | 0.67 |
| PointGroup | PointGroup native | Base | 0.6079 | 0.2638 | 0.3353 | 0.6872 | 19.6% | 19.6% | 12.17 |
| PointGroup | PointGroup native | ADPV | 0.7963 | 0.5605 | 0.5902 | 0.6729 | 41.2% | 41.2% | 10.00 |
| PointGroup | Watershed-3D | Base | 0.6272 | 0.4136 | 0.4966 | 0.7775 | 39.2% | 39.2% | 6.17 |
| PointGroup | Watershed-3D | ADPV | 0.8141 | 0.8141 | 0.8121 | 0.7646 | 78.4% | 78.4% | 1.67 |
| PointGroup | MeanShift | Base | 0.6722 | 0.4718 | 0.5517 | 0.7555 | 47.1% | 47.1% | 5.50 |
| PointGroup | MeanShift | ADPV | 0.8463 | 0.8764 | 0.8597 | 0.7574 | 85.3% | 85.3% | 1.00 |

说明：全部 18 个配置的实例覆盖和性状覆盖均由 v5 逐株表直接审计；evaluator 的 
_trait_matched_pairs` 仅作为对照字段保留。不同定义不能混称为同一个 coverage。

## 3. 同株配对性状结果

负值表示 ADPV 绝对误差降低。括号内为 bootstrap 95% CI；星号基于 Holm 校正后的 Wilcoxon 检验。

| 模型 | n | Height Δ (cm) | Crown Δ (cm) | Volume Δ (cm³) | Compactness Δ |
|---|---:|---:|---:|---:|---:|
| RandLA-Net | 40 | +0.281 [+0.014, +0.742] * | -4.348 [-6.804, -2.011] ** | -197.531 [-364.751, -65.019] ** | -0.001 [-0.002, -0.000] * |
| PointNet2-RGB | 48 | +0.211 [-0.013, +0.487] * | -4.073 [-6.770, -1.621] * | -303.645 [-513.973, -121.415] * | -0.002 [-0.003, -0.001] ** |
| PointNeXt-L | 37 | -0.044 [-0.602, +0.531] | -4.215 [-7.317, -1.525] | -48.838 [-159.820, +58.223] | -0.002 [-0.004, -0.001] |
| PointGroup | 38 | +0.048 [-0.073, +0.231] | -1.282 [-2.907, -0.003] | -86.918 [-220.638, -1.790] | -0.000 [-0.001, +0.001] |

需要注意：RandLA-Net 的株高误差显著增加（Holm p=0.0368）；PointNet2-RGB 的株高点估计增加且 Wilcoxon Holm p=0.0454，但 bootstrap 95% CI 包含 0，证据不一致，不能直接宣称显著恶化。不能把冠幅和体积改善解释为所有性状一致改善。

## 4. 逐场景分割增益

| 模型 | 配置 | ΔF1 均值 [95% CI] | F1 改善场景 | ΔMAE 均值 |
|---|---|---:|---:|---:|
| RandLA-Net | Watershed-3D | +0.284 [+0.094, +0.423] | 5/6 | -3.33 |
| RandLA-Net | MeanShift | +0.061 [-0.026, +0.155] | 3/6 | -1.83 |
| PointNet2-RGB | Watershed-3D | +0.412 [+0.330, +0.531] | 6/6 | -4.33 |
| PointNet2-RGB | MeanShift | +0.021 [-0.059, +0.114] | 2/6 | -2.33 |
| PointNeXt-L | Watershed-3D | +0.307 [+0.154, +0.464] | 6/6 | -3.83 |
| PointNeXt-L | MeanShift | +0.094 [-0.001, +0.194] | 3/6 | -2.67 |
| PointGroup | PointGroup native | +0.255 [+0.106, +0.404] | 4/6 | -2.17 |
| PointGroup | Watershed-3D | +0.315 [+0.226, +0.371] | 6/6 | -4.50 |
| PointGroup | MeanShift | +0.308 [+0.119, +0.429] | 5/6 | -4.50 |

Watershed-3D 在 6/6 个测试场景中均提升 F1（PointNet2-RGB、PointNeXt-L、PointGroup）；RandLA-Net 为 5/6，cloudR9 出现负增益。MeanShift 的场景波动明显更大，不能只报告总体均值。 PointGroup native 在 cloudR9 上 Base 和 ADPV 均为 0/20 匹配，F1 均为 0，因此该场景的 Δinstance mIoU 无定义，图 S3 用 0/20 标注。 进一步分解表明，在 9 个 Base/ADPV 方法对中，两侧都匹配的同一批实例的 mean IoU 全部上升（+0.0016 至 +0.0692）；部分 PointGroup 配置的总体 mIoU 下降主要来自新增匹配实例的构成效应，见 Figure S4 和 Table S9。Figure S4/S9 中的 IoU 是逐株可审计的匹配实例 mean IoU，其中 “All matched” 为全部匹配植株的池化值，不等同于 evaluator 的宏观 mIoU。

## 5. 固定测试集效率

| 模型 | 语义推理 ms | 聚类 ms | ADPV 增量 ms | ADPV 总耗时 ms | 相对增量 | Base FPS | ADPV FPS | GPU 峰值 MB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| RandLA-Net | 1114.4 | 325.7 | 126.3 | 1690.2 | 7.6% | 0.77 | 0.72 | 5984 |
| PointNet2-RGB | 884.8 | 290.9 | 125.9 | 1423.1 | 8.6% | 0.89 | 0.83 | 6327 |
| PointNeXt-L | 1451.2 | 290.8 | 102.6 | 1965.1 | 4.9% | 0.59 | 0.57 | 431 |
| PointGroup | 659.2 | 334.1 | 110.1 | 1225.4 | 9.9% | 1.23 | 1.13 | 841 |

协议：RTX 5070；6 个固定测试场景；每个场景 Base/ADPV 各计时 2 次取较快值；排除模型加载和第一场景 warm-up。PointGroup 使用与主表一致的 clustering（语义分支）配置。

## 6. 最终图件

- `revision_data/final_v5/figures/fig7_paired_trait_delta.png|pdf`：替代原论文图 7 的同株配对差值图。
- `revision_data/final_v5/figures/fig8_sensitivity_trainval.png|pdf`：仅训练+验证场景的参数敏感性。
- `revision_data/final_v5/figures/fig10_efficiency_fixed_test.png|pdf`：固定 6 测试场景的效率图。
- `revision_data/final_v5/figures/figS_scene_method_delta_heatmap.png|pdf`：逐场景 ΔF1/ΔMAE 补充图。
- `revision_data/final_v5/figures/figS_paired_trait_identity.png|pdf`：同株 Base/ADPV 绝对误差 identity 图。
- `revision_data/final_v5/figures/figS_scene_instance_miou_heatmap.png|pdf`: per-scene instance mIoU delta.
- `revision_data/final_v5/figures/figS_adpv_effect_decomposition.png|pdf`: ADPV instance-recovery and IoU-composition decomposition.
- 
## 7. 数据与复现

- 完整审计：`revision_data/final_v5/data/AUDIT_REPORT.md`
- 结果包说明：`revision_data/final_v5/README.md`
- 效率协议：`revision_data/final_v5/data/EFFICIENCY_PROTOCOL.md`
- 复现入口：`revision_data/tools/build_v5_scene_plant_tables.py`、`build_final_v5_assets.py`、`benchmark_fixed_test_efficiency.py`、`summarize_efficiency_v5.py`、`make_final_v5_figures.py`。

## 8. 论文写作时的约束

- 不再引用旧 `paired_trait_statistics_v4.csv` 的数字。
- 不再把 `matched_plants` 与 `trait_matched_pairs` 混用。
- 不再使用旧图 7 的 86→186 覆盖叙述。
- 不再把 efficiency 的 14 个旧场景写成 fixed test set。
- 逐株映射已覆盖全部 18 个配置；Main-text trait analysis uses Watershed-3D; all-method paired statistics are in the supplement.




