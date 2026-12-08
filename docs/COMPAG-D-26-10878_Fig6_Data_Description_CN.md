# Figure 6 数据描述（当前合成图版本）

生成日期：2026-12-05  
数据目录：`revision_data/final_v6_ransac/figures/all_subfigures_without_titles/fig6/`

## 1. 图的定位

Figure 6 是**固定测试集上的定性粘连案例展示**，用于说明在相同场景、相同参考植株和相同冻结参数下，Base 实例分割与 DPVIS/ADPV 细化后的实例恢复差异。

它不是随机抽样图，也不用于计算整测试集 F1、mIoU 或泛化性能。图中三个场景均来自固定的六个测试场景；这些场景和植株未参与训练或参数选择。

当前实际合成的 Fig. 6 为：

- 3 行：`cloudR2`、`cloudR12`、`cloudR14`
- 合成图尺寸：`10682 × 5441`，PNG 为 RGBA，约 600 dpi
- 同时提供 `fig6_composite.pdf`
- 文件夹中共有 24 张单独子图；由于 Raw 在 PointGroup 与 RandLA-Net 两个目录下各保存一次，合成图实际使用 21 个面板

当前合成图没有单独的 GT 实例彩色面板。Raw 图是空间参照，GT instance ID 通过清单文件和逐株指标表追溯，不能把 Raw 图误写为“GT 实例分割图”。

## 2. 场景与标注植株

行映射以 `fig6_composite_source_manifest.csv` 为准。

| 行 | 场景 | 图中株数 | GT 实例 ID | 对应 plant ID |
|---:|---|---:|---|---|
| 1 | cloudR2 | 3 | 3–5 | cloudR2_P003–cloudR2_P005 |
| 2 | cloudR12 | 4 | 19–22 | cloudR12_P019–cloudR12_P022 |
| 3 | cloudR14 | 6 | 14–19 | cloudR14_P014–cloudR14_P019 |

所选植株的 GT 点数如下：

| 场景 | GT ID | 点数 |
|---|---:|---:|
| cloudR2 | 3 | 8,689 |
| cloudR2 | 4 | 6,920 |
| cloudR2 | 5 | 7,425 |
| cloudR12 | 19 | 9,663 |
| cloudR12 | 20 | 10,374 |
| cloudR12 | 21 | 8,113 |
| cloudR12 | 22 | 8,613 |
| cloudR14 | 14 | 10,552 |
| cloudR14 | 15 | 12,032 |
| cloudR14 | 16 | 9,766 |
| cloudR14 | 17 | 9,022 |
| cloudR14 | 18 | 9,998 |
| cloudR14 | 19 | 5,119 |
| 合计 | 13 株 | 116,286 |

## 3. 七列表示的处理阶段

从左到右依次为：

| 列 | 面板 | 含义 |
|---:|---|---|
| 1 | Raw point cloud | 原始场景点云，保留 RGB，用于显示完整场景和粘连关系 |
| 2 | PointGroup: Ground filtered + semantic | 地面去除后的 PointGroup 甘蓝语义点，保留原始 RGB |
| 3 | PointGroup: Instance segmentation | PointGroup 语义结果上的 Watershed-3D Base 实例分割，未启用 DPVIS |
| 4 | PointGroup: DPVIS / ADPV | 在 Base 上启用 PCA 拆分、碎片投票与 KNN-R 的最终 ADPV 结果 |
| 5 | RandLA-Net: Ground filtered + semantic | 地面去除后的 RandLA-Net 甘蓝语义点，保留原始 RGB |
| 6 | RandLA-Net: Instance segmentation | RandLA-Net 语义结果上的 Watershed-3D Base 实例分割，未启用 DPVIS |
| 7 | RandLA-Net: DPVIS / ADPV | 在 Base 上启用 PCA 拆分、碎片投票与 KNN-R 的最终 ADPV 结果 |

图中 Base 与 DPVIS/ADPV 的区别是实例细化流程；两者使用同一 backbone 的同一语义分割结果。PointGroup 和 RandLA-Net 之间的语义点集不完全相同，因此跨 backbone 的差异不能全部归因于实例后处理。

PointGroup 配置中保留了其候选 proposal 的 NMS 选择，但当前图的最终实例构建方法是 **Watershed-3D**；不应把该图描述成以 PointGroup-NMS 作为最终实例输出的对比。

视觉编码上，Raw 与语义面板保留原始 RGB；Base 和 DPVIS/ADPV 面板使用离散实例调色板。实例颜色只用于区分同一面板内的预测实例，不保证跨面板或跨行颜色一致；出现一个颜色块也不等于该块在 IoU ≥ 0.5 下匹配成功。

## 4. 场景级点云与语义分割数据

| 场景 | 原始点数 | 清洗后点数（SOR + RANSAC 地面去除） | PointGroup 语义甘蓝点 | RandLA-Net 语义甘蓝点 |
|---|---:|---:|---:|---:|
| cloudR2 | 152,023 | 127,124 | 71,923 | 73,811 |
| cloudR12 | 446,746 | 397,653 | 342,444 | 349,357 |
| cloudR14 | 224,349 | 185,103 | 170,317 | 174,429 |

语义甘蓝点数只说明语义掩码规模，不等于正确实例数，也不等于 GT 点数。

## 5. 整场景实例结果概览

以下统计来自 `fig6_final_025_0985_20261129/RUN_SUMMARY.json`，并在逐株指标表中核对。`匹配`按 IoU ≥ 0.5 统计；`预测实例`是方法输出的实例数，二者不是同一个概念。

| 场景 | 模型 | Base 预测/匹配 | ADPV 预测/匹配 | 场景 GT 数 |
|---|---|---|---:|---:|---:|
| cloudR2 | PointGroup + Watershed-3D | 4 / 1 | 8 / 8 | 8 |
| cloudR2 | RandLA-Net + Watershed-3D | 6 / 4 | 8 / 8 | 8 |
| cloudR12 | PointGroup + Watershed-3D | 17 / 9 | 29 / 21 | 30 |
| cloudR12 | RandLA-Net + Watershed-3D | 20 / 13 | 29 / 22 | 30 |
| cloudR14 | PointGroup + Watershed-3D | 16 / 11 | 21 / 17 | 19 |
| cloudR14 | RandLA-Net + Watershed-3D | 14 / 11 | 18 / 18 | 19 |

格式为“预测实例数 / 匹配 GT 数”。ADPV 的预测实例数增加不一定代表全部正确；例如 cloudR12 的 PointGroup ADPV 输出了更多实例，但只有 21/30 个 GT 达到 IoU ≥ 0.5。

## 6. Figure 6 所选 13 株的逐株指标

表中数值格式为 `匹配标记 / IoU`。`0` 或 `—` 表示该 GT 未在 IoU ≥ 0.5 下匹配；IoU 为 0 的行不能仅凭颜色判断为成功恢复。

| 场景 | GT ID | GT 点数 | PointGroup Base | PointGroup ADPV | RandLA-Net Base | RandLA-Net ADPV |
|---|---:|---:|---:|---:|---:|---:|
| cloudR2 | 3 | 8,689 | 0 / — | 1 / 0.8320 | 1 / 0.7019 | 1 / 0.7019 |
| cloudR2 | 4 | 6,920 | 0 / — | 1 / 0.6630 | 0 / — | 1 / 0.5189 |
| cloudR2 | 5 | 7,425 | 0 / — | 1 / 0.7883 | 1 / 0.5584 | 1 / 0.7804 |
| cloudR12 | 19 | 9,663 | 0 / — | 0 / — | 0 / — | 1 / 0.6559 |
| cloudR12 | 20 | 10,374 | 0 / — | 0 / — | 0 / — | 0 / — |
| cloudR12 | 21 | 8,113 | 0 / — | 0 / — | 0 / — | 0 / — |
| cloudR12 | 22 | 8,613 | 1 / 0.5527 | 1 / 0.8361 | 1 / 0.6599 | 1 / 0.6599 |
| cloudR14 | 14 | 10,552 | 1 / 0.7764 | 1 / 0.7764 | 1 / 0.7731 | 1 / 0.7731 |
| cloudR14 | 15 | 12,032 | 0 / — | 1 / 0.7471 | 0 / — | 1 / 0.5812 |
| cloudR14 | 16 | 9,766 | 0 / — | 1 / 0.8316 | 0 / — | 1 / 0.8675 |
| cloudR14 | 17 | 9,022 | 1 / 0.7500 | 1 / 0.7500 | 1 / 0.7076 | 1 / 0.8197 |
| cloudR14 | 18 | 9,998 | 1 / 0.7944 | 1 / 0.7944 | 1 / 0.7054 | 1 / 0.8383 |
| cloudR14 | 19 | 5,119 | 1 / 0.8703 | 1 / 0.8703 | 1 / 0.8736 | 1 / 0.7461 |

## 7. 分场景观察

### cloudR2

- PointGroup：Base 为 0/3，ADPV 为 3/3。
- RandLA-Net：Base 为 2/3，ADPV 为 3/3。
- 这是三种场景中实例恢复最清楚的一组；GT 3–5 在 ADPV 下均达到 IoU ≥ 0.5。

### cloudR12

- PointGroup：Base 为 1/4，ADPV 仍为 1/4；GT 22 的 IoU 从 0.5527 提高到 0.8361，但 GT 19–21 仍未匹配。
- RandLA-Net：Base 为 1/4，ADPV 为 2/4；新增 GT 19，GT 20–21 仍未匹配。
- 视觉上出现多个颜色块，不等于四个 GT 均恢复；该场景必须保留“部分改善但仍有失败”的描述。

### cloudR14

- PointGroup：Base 为 4/6，ADPV 为 6/6。
- RandLA-Net：Base 为 4/6，ADPV 为 6/6。
- 两种 backbone 都在该案例中新增匹配 GT 15 和 GT 16；但已匹配植株的 IoU 并不保证全部上升，例如 RandLA-Net 的 GT 19 从 0.8736 降至 0.7461，仍达到匹配阈值。

## 8. 汇总与解释边界

对 Figure 6 所选 13 株作描述性汇总：

| 模型 | Base 匹配 | ADPV 匹配 | 变化 |
|---|---:|---:|---:|
| PointGroup + Watershed-3D | 5 / 13 | 10 / 13 | +5 |
| RandLA-Net + Watershed-3D | 7 / 13 | 11 / 13 | +4 |

可以支持的结论：

1. Figure 6 显示 DPVIS/ADPV 在部分强粘连案例中恢复了 Base 漏掉的植株，尤其是 cloudR2 和 cloudR14。
2. 在同一 backbone 内，Raw、语义输入和 GT 植株相同，Base→ADPV 的差异可解释为实例细化带来的变化。
3. ADPV 并非在所有场景中完全恢复；cloudR12 仍存在明显的欠分割或实例碎片化失败。
4. 这些结果与逐株指标一致，而不是仅凭颜色区块推断。

不能支持的结论：

1. 不能把 Figure 6 的 5/13→10/13 或 7/13→11/13 写成整测试集 F1、整体提升率或总体泛化性能。
2. 不能因为 cloudR12 出现多个颜色块就写成“四株全部恢复”。
3. 不能用该图替代整测试集的 precision、recall、F1、instance mIoU 和统计检验。
4. 不能把跨 backbone 的颜色差异全部解释为 ADPV 的贡献，因为两个 backbone 的语义掩码本身不同。

## 9. 建议图注

**中文简版：**

> 图 6. 固定测试集中强粘连甘蓝的定性实例恢复案例。三行分别为 cloudR2（GT 3–5，3 株）、cloudR12（GT 19–22，4 株）和 cloudR14（GT 14–19，6 株）。列依次为原始点云、PointGroup 地面滤波与语义分割、PointGroup Base 与 DPVIS/ADPV，以及 RandLA-Net 地面滤波与语义分割、RandLA-Net Base 与 DPVIS/ADPV。所有面板使用相同的场景和冻结参数 `min_peak_dist_m = 0.25 m`、`valley_depth_rel = 0.985`；Base 为未启用 DPVIS/kNN-R 的 Watershed-3D 结果。该图为挑战性案例的定性展示，不代表整测试集平均性能。

**英文简版：**

> **Figure 6.** Qualitative instance recovery for strongly adhered cabbage plants from the fixed test split. Rows show cloudR2 (GT 3–5; 3 plants), cloudR12 (GT 19–22; 4 plants), and cloudR14 (GT 14–19; 6 plants). Columns show the raw point cloud, PointGroup ground-filtered semantic output, PointGroup Base and DPVIS/ADPV, and RandLA-Net ground-filtered semantic output, RandLA-Net Base and DPVIS/ADPV. All panels use the same scenes and the frozen setting `min_peak_dist_m = 0.25 m` and `valley_depth_rel = 0.985`. Base denotes Watershed-3D without DPVIS/kNN-R. These are challenging qualitative examples and do not represent whole-test-set average performance.

## 10. 配置和追溯文件

关键参数：

- `min_peak_dist_m = 0.25 m`
- `valley_depth_rel = 0.985`
- 参数来源：训练/验证数据；在测试集评价前冻结
- PointGroup Base：`configs/pointgroup_watershed_base_v6.yaml`
- PointGroup ADPV：`configs/pointgroup_watershed_adpv_v6.yaml`
- RandLA-Net Base：`configs/ransac_retrain_20261111/randla_net_watershed_base_retrained.yaml`
- RandLA-Net ADPV：`configs/ransac_retrain_20261111/randla_net_watershed_adpv_retrained.yaml`

主要来源：

- `revision_data/final_v6_ransac/figures/all_subfigures_without_titles/fig6/fig6_composite_source_manifest.csv`
- `revision_data/final_v6_ransac/fig6_final_025_0985_20261129/RUN_SUMMARY.json`
- `revision_data/final_v6_ransac/main_unified_final_025_0985_20261129/scene_plant_method_metrics.csv`
- `revision_data/final_v6_ransac/fig6_ply_retrained_20261111/cloudR{2,12,14}_01_Raw.ply`
- `revision_data/final_v6_ransac/fig6_ply_retrained_20261111/cloudR{2,12,14}_02_NonGround_RANSAC.ply`

## 11. 版本注意事项

当前文件夹的 `fig6_composite_source_manifest.csv` 明确给出：

- cloudR2：GT 3–5
- cloudR12：GT 19–22
- cloudR14：GT 14–19

以下较早文件与当前合成图不是同一版选例，不能混用来解释本图：

- `revision_data/final_v6_ransac/fig6_full_scene_final_20261129/ANNOTATION_MANIFEST.csv`
- `revision_data/final_v6_ransac/fig6_ply/ANNOTATION_MANIFEST.csv`
- `docs/COMPAG-D-26-10878_Fig6_Selection_Guide.md` 中较旧的 K1/K2/K3、P001–P006 选例说明

若论文采用当前 `all_subfigures_without_titles/fig6/fig6_composite.png`，场景、GT ID、植株数和逐株指标均应以本节所列当前 manifest 和固定测试集指标表为准。
