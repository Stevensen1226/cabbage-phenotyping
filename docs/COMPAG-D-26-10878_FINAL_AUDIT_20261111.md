# COMPAG-D-26-10878 最终一致性审计（2026-11-11 创建；2026-11-29 修订）

## 总体状态

实验复核报告、论文替换稿、主表、配对性状、受控消融、参数敏感性、效率、图和投稿材料已统一到同一固定测试队列及修正后的 KNN-R 评估链。本文件保留为审计入口；逐项自动检查结果见 `COMPAG-D-26-10878_FINAL_AUDIT_20261129.md`。

## 关键口径

- 数据：23 场景 / 365 株。
- 划分：13 训练场景 / 203 株；4 验证场景 / 60 株；6 测试场景 / 102 株。
- 测试场景：cloudR2、cloudR5、cloudR9、cloudR12、cloudR14、cloudR18。
- 主表：26 个配置 × 6 场景 = 156 条场景级评价（18 个主要配置 + 8 个 HDBSCAN 配置）。
- 逐株映射：主表 26 个配置 × 102 株 = 2652 行。
- 逐场景/逐株增益：已生成场景 ΔF1、新增匹配、丢失匹配和同株 ΔIoU。
- 性状：4 模型 × 4 性状；配对样本 50/45/36/35。
- 消融：2 模型 × 3 状态 × 2 数据集；共 60 条场景级记录。
- 敏感性：单因素公共网格切片 + 有效阈值 5×5 联合网格；17 个训练/验证场景中的 21 个粘连簇；25 个参数组合；6 个测试场景全部排除。
- 效率：4 backbone × 6 固定测试场景；ADPV 包含 KNN-R。
- HDBSCAN：4 backbone × Base/ADPV × 6 测试场景；参数 min_cluster_size=500、min_samples=10、EOM。

## 主要结果

- Watershed-3D 四模型平均 ADPV F1：0.8629；Base：0.4924；提升 +0.3705。
- MeanShift 四模型平均 ADPV F1：0.8699；Base：0.8091；提升 +0.0608。
- 最高 ADPV F1：0.9094（RandLA-Net + MeanShift）；PointNet2-RGB + Watershed-3D 为 0.8866。
- 冠幅直径误差在四个 backbone 上均显著改善。
- 株高变化均不显著。
- α-shape 体积误差仅 RandLA-Net 在 Holm 校正后显著改善；PointNet2-RGB、PointNeXt-L 和 PointGroup 均不显著。
- 紧凑度在四个 backbone 上均不显著。
- ADPV 增量：158.8–207.6 ms/场景，5.52%–12.46%；GPU 峰值低于 6.29 GB。
- HDBSCAN Base F1：0.0278–0.0581；HDBSCAN+ADPV F1：0.7757–0.8450。
- 最终主配置：0.25/0.985；0.30/0.90 仅作为历史审计基线保留。

## 核心文件

- 实验复核报告：`docs/COMPAG-D-26-10878_Fixed_Cohort_Results_CN.md`
- 论文替换稿：`docs/COMPAG-D-26-10878_Revised_Manuscript_Text.md`
- Cover letter：`docs/COMPAG-D-26-10878_Cover_Letter.md`
- 主结果与 2652 行映射：`revision_data/final_v6_ransac/main_unified_final_025_0985_20261129/`
- 配对性状：`revision_data/final_v6_ransac/paired_final_025_0985_20261129/`
- 消融：`revision_data/final_v6_ransac/ablation_final_025_0985_20261129/`
- 有效阈值 5×5 联合敏感性：`revision_data/final_v6_ransac/joint_hyperparam_sensitivity_active_20261127/`
- HDBSCAN 补充基线：`revision_data/final_v6_ransac/hdbscan_final_025_0985_20261129/`
- 效率：`revision_data/final_v6_ransac/efficiency_final_025_0985_20261129/`
- 图表：`revision_data/final_v6_ransac/figures/`
- 投稿表：`revision_data/final_v6_ransac/manuscript_tables_final_20261129/`

## 仍需人工完成

1. 在最终期刊模板中把 Figure 9 放入 supplementary，并保留 exploratory cross-crop generalization 图注。
2. 将替换稿、表和 Figure 6/7/8/10 放入期刊可编辑模板。
3. 生成最终 PDF 后再次核对图表号、页数和小数位。