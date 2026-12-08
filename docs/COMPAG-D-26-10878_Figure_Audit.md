# COMPAG-D-26-10878 图片修改审计（2026-12-01）

## 结论

The revised manuscript uses Figures 1-9. Parameter-sensitivity plots are internal audit artifacts and are not part of the manuscript figure sequence.

- Figure 6 已完成主图与全场景补充图。
- Figure 7 (paired traits) and Figure 9 (efficiency) were regenerated at the final operating point `0.25/0.985`.
- Figure 8 仅作为外部作物探索性证据，不作为固定队列泛化证据。
- Figures 1-5 为采集、预处理、方法流程或概念图，不需要按固定测试队列重算。

## 逐图判断

| 图号 | 当前内容 | 状态 | 处理说明 |
|---|---|---|---|
| Figure 1 | 实验地点和无人机采集 | 保留 | 地图、坐标和地区标注当前一致。 |
| Figure 2 | 原始点云、去噪、去地面流程 | 保留 | 属于预处理方法图，与测试队列无关。 |
| Figure 3 | ADPV 总流程 | 保留 | 概念图与最终方法一致；核对参数名即可。 |
| Figure 4 | DPVIS 世界坐标、局部坐标、密度曲线、切割面 | 保留 | 概念图保留。 |
| Figure 5 | KNN-R 前后点云示意 | 保留 | 概念图与最终 ADPV 路径一致。 |
| Figure 6 | 粘连场景定性结果 | 已完成 | K1 = cloudR12（P001–P003）；K2 = cloudR2（P003–P005）；K3 = cloudR14（P003–P006）。主图显示 GT、RandLA-Net Base/ADPV、PointGroup Base/ADPV；全场景标注作为补充图。 |
| Figure 7 | 同株配对性状差值 | 已替换 | `fig7_paired_trait_delta`；n = 50/45/36/35，含 bootstrap 95% CI 和 Holm 校正。 |
| Figure 8 | maize/rapeseed cross-crop qualitative results | Exploratory only | Qualitative transferability only; not quantitative generalization evidence. |
| Figure 9 | Fixed-test efficiency | Replaced | `fig10_efficiency_fixed_test_20261129`；4 backbones、6 scenes、102 plants；包含完整 ADPV/KNN-R。 |
| Internal diagnostic | 2026-12-01 两阶段选参与采样率审计 | Internal audit only | Stage 1 在 100% 验证集上冻结 `0.25/0.985`；Stage 2 使用同一参数评价 100%/50%/10%/5%。不进入论文图序、主表或补充主证据。 |

## 当前替换文件

- `revision_data/final_v6_ransac/figures/fig6_main_final_025_0985_20261129.png`
- `revision_data/final_v6_ransac/figures/fig6_main_final_025_0985_20261129.pdf`
- `revision_data/final_v6_ransac/figures/fig6_full_scene_annotation_final_025_0985_20261129.png`
- `revision_data/final_v6_ransac/figures/fig6_full_scene_annotation_final_025_0985_20261129.pdf`
- `revision_data/final_v6_ransac/figures/fig7_paired_trait_delta.png`
- `revision_data/final_v6_ransac/figures/fig7_paired_trait_delta.pdf`
- `revision_data/final_v6_ransac/figures/fig10_efficiency_fixed_test_20261129.png`
- `revision_data/final_v6_ransac/figures/fig10_efficiency_fixed_test_20261129.pdf`
- `revision_data/final_v6_ransac/figures/figS_paired_trait_identity.png`
- `revision_data/final_v6_ransac/figures/figS_paired_trait_identity.pdf`

## 当前内部参数诊断文件

- `revision_data/final_v6_ransac/sequential_sampling_20261201/stage1_100pct_selection_heatmap.png`
- `revision_data/final_v6_ransac/sequential_sampling_20261201/stage1_100pct_selection_heatmap.pdf`
- `revision_data/final_v6_ransac/sequential_sampling_20261201/stage2_frozen_parameter_sampling_curves.png`
- `revision_data/final_v6_ransac/sequential_sampling_20261201/stage2_frozen_parameter_sampling_curves.pdf`
- `revision_data/final_v6_ransac/sequential_sampling_20261201/stage2_proxy_sampling_curve.png`
- `revision_data/final_v6_ransac/sequential_sampling_20261201/stage2_proxy_sampling_curve.pdf`

## 当前数值口径

- 主表：26 个配置，固定 6 个测试场景、102 株 GT。
- 最高 ADPV F1：0.9094（RandLA-Net + MeanShift）；PointNet2-RGB + Watershed-3D 为 0.8866。
- 性状：4 个模型 × 4 个性状；配对样本 50/45/36/35。
- 效率：ADPV 增量 158.8–207.6 ms/场景，完整流水线相对开销 5.52%–12.46%。
- 参数冻结：4 个验证场景、2 个模型、25 个参数对、200 条记录；选中 `0.25/0.985`。
- Figure 6 全场景标注清单：`revision_data/final_v6_ransac/fig6_full_scene_final_20261129/ANNOTATION_MANIFEST.csv`。

## 最优先处理

1. Keep Figure 8 as exploratory cross-crop evidence and keep parameter-sensitivity figures outside the manuscript sequence.
2. Insert Figures 6, 7, 8, and 9 into the journal template.
3. 生成最终 PDF 后再次核对图表号、页数和小数位。
