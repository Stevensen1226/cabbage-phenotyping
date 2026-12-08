# COMPAG-D-26-10878 原论文与当前修回实验差异及改稿清单

> 文档用途：根据原稿 `main.pdf` 与当前固定测试集修回实验，逐项列出“哪些实验结论已经变化、论文必须怎么改、哪些旧表述不能保留”。本文档只做差异审计和改稿指导，不修改原 PDF，也不重新解释未经确认的实验数据。  
> 原稿：`C:\Users\steve\Desktop\main.pdf`（37 页）  
> 原稿 SHA256：`5544672441BD44D7273258DC413743FA4FE633267078D458A89D1742BB5A3047`  
> 核对日期：2026-12-03  
> 前稿编号：**COMPAG-D-26-10878**

## 1. 一句话结论

当前修回工作不是“把原稿数字替换一下”，而是把评价协议从**随机划分、非固定测试对象、非配对性状比较**改成了**固定场景级 13/4/6 划分、统一 6 场景/102 株测试 registry、同株配对性状分析、验证集冻结 ADPV 参数**。因此原稿的数据划分、训练设置、主结果表、性状图、消融、参数敏感性、跨作物结论、效率结果以及 Abstract/Conclusion 都需要同步改写；只改表格数字会造成 Methods 与 Results 再次不一致。

## 2. 修改优先级总表

| 优先级 | 修改对象 | 必须做的事 | 不改的后果 |
|---|---|---|---|
| P0 | 数据划分与泄漏 | 删除 “randomly partitioned”；改为固定 scene-level 13/4/6；给出测试场景和 102 株 registry；说明 test scenes 未参与 checkpoint/参数选择 | 编辑仍会判定测试队列不一致、无法核查 |
| P0 | 主结果 | 用固定 6 场景/102 株的 26 配置结果替换原 Table 2；删除 F1=0.978 及其推导 | 新旧结果不可对应，主结论不可复现 |
| P0 | 性状比较 | 删除 86→186 的非配对比较；改为同一 `(scene_id, plant_id, gt_instance_id)` 的 Base/ADPV 配对 | 无法区分 refinement 效应和植株组差异 |
| P0 | ADPV 参数与公式 | `0.35 m/0.90` 改为 `0.25 m/0.985`；处理 Eq. 8 的 `max(theta0,0.98)` 失效问题；更新 KNN-R 阈值 | Methods 与最终运行配置不一致 |
| P0 | 训练与 checkpoint | 删除“所有模型 from scratch、统一 Table 1”；逐模型披露 checkpoint 来源和配置 | 公平性与可复现性说明不成立 |
| P1 | 定性图、消融、效率 | 替换 Figure 6、Figure 7、Table 4、效率图和所有对应数字/结论 | 图注、数字和结论互相冲突 |
| P1 | 跨作物泛化 | 标题和结论改为 exploratory cross-crop evidence，不作 quantitative generalization | 超出当前证据边界 |
| P1 | 图表编号 | 删除旧参数敏感性主图，重排 Figure 8/9；处理 Table 5/6 编号缺口 | 正文交叉引用可能错误 |
| P1 | Cover letter | 明确写出前稿编号，并逐条说明测试队列和配对性状修改 | 不符合新投稿要求 |

## 3. 核心差异总表

| 项目 | 原论文 | 当前修回实验 | 论文处理 |
|---|---|---|---|
| 数据划分 | “randomly partitioned into 13/4/6 sub-regions”，并声称 balanced distribution | 固定 scene-level 13/4/6；训练 13 场景/203 株、验证 4 场景/60 株、测试 6 场景/102 株 | 重写 Section 2.1；删除 random 和 balanced 的随机性叙述 |
| 测试场景 | 原稿未建立可核查的固定测试 registry | cloudR2、cloudR5、cloudR9、cloudR12、cloudR14、cloudR18 | 正文列出 6 场景；补充材料给出场景—植株 registry |
| 测试植株数 | 原稿主结果和性状使用不同有效样本组 | 固定 registry 为 102 株；每个模型、每种方法均在同一 registry 上评价 | 明确“102 是 registry 总数，不是每个模型的配对样本数” |
| 训练策略 | 所有 baseline 从零训练，统一 Table 1 | RandLA-Net、PointNeXt-L 在 RANSAC 非地面数据上重训；PointNet2-RGB 和 PointGroup 保留旧 checkpoint | 删除统一训练表；改为逐模型 checkpoint 说明 |
| ADPV 工作点 | `Lvalley=0.35 m`，`theta0=0.90` | `min_peak_dist_m=0.25 m`，`valley_depth_rel=0.985` | 更新 Methods、公式、结果、摘要和结论 |
| 参数选择 | 25 个粘连簇、每簇 40 次重复，按采样率综合选参 | Stage-1 在 4 个验证场景、2 个模型、25 个参数对、200 条记录上选参；测试场景排除 | 旧 Table 3/Fig. 8 不能原样保留；当前策略为内部审计或补充材料 |
| 主结果 | 原 Table 2；最优 F1=0.978 | 固定队列 26 配置；最优 F1=0.9094（RandLA-Net + MeanShift） | 整体替换原 Table 2 及所有推导 |
| 性状 | Base/ADPV 使用不同植株组，coverage 86→186 | 同一植株配对；n=50/45/36/35；报告配对差值、bootstrap 95% CI、Holm 校正 | 替换原 Fig. 7 和性状段落 |
| 消融 | Table 4 的旧三行数字，称 KNN-R 增益有限 | Base / Split only / Split+merge 三态；validation 与 test 均报告 | 替换旧 Table 4，删除“kNN-R 增益有限”旧结论 |
| 跨作物 | “Cross-Crop Generalization Performance”，称 confirm generalization | maize/rapeseed 仅作定性探索，不参与训练、调参或模型选择 | 改为 exploratory evidence，限制结论 |
| 效率 | RTX 5070 12 GB、14 场景、3 backbones、旧 latency | NVIDIA GB10、6 个固定测试场景/102 株、4 backbones、完整 ADPV/KNN-R 路径 | 整体替换效率图和数值 |
| 图序 | Figures 1–10 | 修订稿使用 Figures 1–9；参数敏感性不进入主图序 | 重排 Figure 8/9 并更新所有交叉引用 |

## 4. 逐项修改说明

### 4.1 数据划分、测试队列与泄漏控制

**原稿位置和问题**

- 原稿 p.5 写的是 “randomly partitioned into training, validation and test sets”，并称 13/4/6 sub-regions 是为了 “balanced distribution”。
- 原稿没有给出固定的 6 个测试场景清单，也没有给出可逐株核查的 test registry。
- 这会导致编辑无法确认分割提升是否来自测试对象变化。

**当前事实**

- 23 个场景、365 株；固定 scene-level 划分为 13/4/6。
- 训练：cloudR1、cloudR4、cloudR7、cloudR8、cloudR10、cloudR11、cloudR13、cloudR15、cloudR17、cloudR19、cloudR21、cloudR22、cloudR23，共 203 株。
- 验证：cloudR3、cloudR6、cloudR16、cloudR20，共 60 株。
- 测试：cloudR2、cloudR5、cloudR9、cloudR12、cloudR14、cloudR18，共 102 株。
- 测试各场景株数分别为 8、9、20、30、19、16，合计 102。
- 同一场景不跨 split；所有植株跟随所属场景。
- 测试场景不参与 checkpoint selection 或 ADPV 参数选择。不能写成“从未见过任何测试结果”，只能写“测试场景未参与参数选择”。

**论文怎么改**

1. 删除 “randomly partitioned” 和 “balanced distribution”。
2. 将 Section 2.1 改为固定 scene-level split；写明 13/4/6、203/60/102。
3. 在正文或补充材料列出 6 个测试场景。
4. 增加 `test_plant_registry.csv`，至少包含 `scene_id, plant_id, gt_instance_id, num_points, center_x, center_y, center_z`。
5. 增加 `scene_plant_method_metrics.csv`，共 `26 configurations × 102 plants = 2,652` 行，字段至少包含 `scene_id, plant_id, gt_instance_id, model, clustering, refinement, matched, pred_instance_id, iou, scene_instance_f1, scene_instance_miou, scene_mae_count`。
6. 在 Methods 明确：train/validation/test 场景互斥；test 只在参数冻结后评价。

**可直接使用的英文表述**

> The field point cloud was divided into 23 spatially contiguous sub-regions containing 365 manually annotated cabbage plants. A fixed scene-level split was used: 13 training scenes (203 plants), four validation scenes (60 plants), and six test scenes (102 plants). No scene occurred in more than one split, and all plants within a scene were assigned to the same split. The test scenes and the complete 102-plant registry are provided in the supplement. The test set was used only for final evaluation; it did not contribute to checkpoint selection or post-processing parameter selection.

### 4.2 预处理与地面滤波参数

**原稿**

- SOR：`k=10`，`sigma=3.5`。
- RANSAC 地平面拟合与地面点移除共用一个距离阈值 `epsilon=0.025 m`。
- Eq. (2) 将该阈值描述为点到拟合平面的距离阈值。

**当前配置**

- SOR 仍为 `k=10`，`sigma=3.5`。
- 体素尺寸为 `0.005 m`。
- RANSAC 平面拟合阈值 `ransac_thresh=0.015 m`。
- 地面点移除阈值 `remove_thresh=0.025 m`。
- 两者不能混写：`ransac_thresh` 控制平面拟合内点，`remove_thresh` 控制最终去地距离；原稿 Eq. (2) 的 `epsilon` 更接近 `remove_thresh`，但必须新增说明平面拟合还使用了 `0.015 m`。

**论文怎么改**

1. 保留 SOR 参数。
2. 在 Eq. (2) 后明确区分：`epsilon_fit=0.015 m`、`epsilon_remove=0.025 m`。
3. 在 Methods 中写出 `voxel_size=0.005 m`，并说明地面滤波与语义分割是先后两个步骤。
4. 检查 Figure 2 图注是否仍与“去噪→去地→语义分割→实例聚类”流程一致。

### 4.3 训练策略与 checkpoint：不能再写“所有模型从零训练”

**原稿问题**

- 原稿 p.14 写 “all baseline models were trained from scratch without modifying parameter configurations”。
- 原稿 Table 1 将 SGD、Momentum=0.9、MultiStepLR、milestones `[80,140,180]`、gamma=0.1、200 epochs、batch=2、4096 points 作为统一配置。
- 当前最终主表不是这个训练协议。

**当前实际口径**

| 模型 | 最终 checkpoint / 训练状态 | 已知训练设置 |
|---|---|---|
| RandLA-Net | `revision_data/runs/ransac_retrain_20261111/randlanet/best.pth`，RANSAC 非地面数据重训 | Adam，lr=0.001，batch=2，最多 200 epochs，CosineAnnealing，early stopping patience=30；最佳验证 mIoU 出现在 epoch 52，完成 82 epochs |
| PointNeXt-L | `revision_data/runs/ransac_retrain_20261111/pointnext_final/best.pth`，RANSAC 非地面数据重训 | AdamW，lr=0.002，batch=2，60 epochs，cosine，min lr=1e-5，weight decay=1e-4；最佳验证 mIoU 出现在 epoch 38 |
| PointNet2-RGB | 保留原 v6 checkpoint，最终主表未用 RANSAC 重训版本替换 | 不应继续套用原 Table 1；只披露 checkpoint 来源、RGB 输入和评价数据 |
| PointGroup | 保留旧 v6 checkpoint：`revision_data/runs/retrain_v4/pointgroup/best.pth` | Adam，lr=0.001，batch=4，200 epochs，StepLR 在 epoch 100 乘 0.5，weight decay=1e-4 |

**特别说明**

- `ransac_retrain_20261111/pointgroup_final/best.pth` 是 RANSAC 重训版本，但未用于最终主表。
- 当前“公平比较”的含义是：同一测试场景、同一 102 株 GT registry、同一语义/实例评价代码和同一 KNN-R 路径；它**不表示四个模型使用同一训练配方**。
- 原 Table 1 不能作为当前所有模型的统一训练表。若期刊要求训练细节，应改成补充材料中的 per-backbone protocol table。

**论文怎么改**

1. 删除 “all baseline models were trained from scratch”。
2. 删除 “without modifying parameter configurations”。
3. 将原 Table 1 改成 Table Sx（per-backbone training protocol），或在 Methods 用一段话逐模型披露。
4. 在 Results 或 Methods 明确 PointGroup 和 PointNet2-RGB 使用保留 checkpoint，避免读者误认为四模型完全同配方重训。
5. 不要用“统一配置”描述训练；只能描述“统一测试与评价协议”。

### 4.4 ADPV 参数、公式和阈值

**原稿**

- `theta0=0.90`。
- 递归终止条件中 `Lvalley < 0.35 m`。
- Eq. (8)：`theta=theta0` 当 `L<=0.60 m`，否则 `theta=max(theta0,0.98)`。
- kNN-R：`theta_n=1500`，`theta_L=0.15 m`。

**当前最终配置**

- `min_peak_dist_m=0.25 m`。
- `valley_depth_rel=0.985`。
- `skeleton_bins=15`。
- `abnormal_diameter=0.60 m`，`abnormal_aspect_ratio=1.6`。
- `merge_min_diameter=0.45 m`，`merge_max_dist=0.30 m`，`merge_max_angle=50°`。
- `fragment_voting.discard_threshold=500`。
- `fragment_voting.merge_threshold=3000`。
- `fragment_length_m=0.20 m`。
- `knn_k=10`。
- `min_cluster_points=2000`。

**Eq. (8) 必须处理的问题**

当前代码仍保留：

```text
if adaptive_thresh and L > 0.60:
    valley_thresh = max(valley_depth_rel, 0.98)
```

但最终 `valley_depth_rel=0.985`，因此：

```text
max(0.985, 0.98) = 0.985
```

该长度分支在最终工作点上完全等价于常数阈值，原 Eq. (8) 的“长簇更宽松”机制已失去实际作用。论文不能继续用原公式暗示不同长度使用不同阈值。

建议两种改法，任选一种：

1. **推荐**：把 Eq. (8) 简化为常数阈值 `theta=theta0=0.985`，并在正文说明峰间距由 `min_peak_dist_m=0.25 m` 控制；
2. 如果坚持保留分段公式，则在文中明确说明最终参数下 `L>0.60 m` 分支与 `theta0` 等价，因此不是实际生效的自适应机制。

同时，`min_peak_dist_m` 在当前实现中是峰间最小距离和簇主轴最小长度约束，不应继续叫原稿的“valley width threshold”。建议统一术语为：

> minimum inter-peak spacing / minimum cluster extent

**KNN-R 阈值不能保留旧值**

- 原稿 `theta_n=1500` 是旧的 fragment point-count threshold。
- 当前最终完整路径使用 `<3000` 点或 `<0.20 m` 作为候选碎片条件；另有 `<500` 点丢弃和 `min_cluster_points=2000` 最终过滤。
- 这不是同一个参数。论文应写成：
  - `N_fragment = 3000`（candidate fragments below 3000 points）
  - `L_fragment = 0.20 m`
  - `N_discard = 500`
  - `N_min_cluster = 2000`
  - `K=10`
- 如果保留原 Eq. (11) 形式，需要重新命名参数，不能继续写 `theta_n=1500, theta_L=0.15 m`。

### 4.5 参数敏感性、参数冻结与“为什么选 0.25/0.985”

**原稿**

- 25 个粘连植株簇。
- 每簇 40 次随机下采样重复。
- 采样率 100%/50%/10%/5%。
- 主要根据 MAE 选 `Lvalley=0.35 m`、`theta0=0.90`。
- 原 Table 3 和 Fig. 8 是该旧实验。

**当前 Stage-1**

- 数据：4 个验证场景 cloudR3、cloudR6、cloudR16、cloudR20。
- 模型：PointNeXt-L、PointGroup。
- 网格：`min_peak_dist_m ∈ {0.20,0.25,0.30,0.35,0.40} m` × `valley_depth_rel ∈ {0.980,0.985,0.990,0.995,1.000}`。
- 规模：25 个参数对 × 2 个模型 × 4 个场景 = 200 条场景—模型记录。
- 主准则：8 条验证记录的 pooled mean instance F1。
- 选定：`0.25/0.985`，F1=0.8105，P=0.8481，R=0.7795，instance mIoU=0.7063，count MAE=1.6250，coverage=77.95%。
- 测试场景未参与该网格。

**当前 Stage-2**

- 7 个粘连簇；每簇每个采样率 15 次重复。
- 采样率 100%/50%/10%/5%；冻结参数仍是 `0.25/0.985`。
- 第二阶段不按采样率重新选参。
- 10%/5% 的端到端实例指标为零，主要来自 `min_cluster_points=2000`、绝对密度过滤和碎片过滤等固定绝对阈值，不能写成“两个 ADPV 参数在低密度下失效”。

**必须披露的非全局最优事实**

- `0.25/0.985` 是预先规定主准则下的最佳参数对，不是所有模型/指标最优。
- PointNeXt-L 单独最优约为 `0.25/0.985`。
- PointGroup 单独最优在 `0.30/0.980–1.000` 附近，F1 约 0.8602；`0.25/0.985` 的 PointGroup F1 为 0.8459。
- Count MAE 单独最优的参数对与 F1 最优不同。

**论文怎么改**

1. 旧 Table 3 和 Fig. 8 不能保留。
2. 若期刊要求展示选参证据：在 Methods 简述两阶段协议，在 Supplement 放 25 组验证表或热图；不要把它作为主结果。
3. 若按当前修订策略不把参数热图放入主图序：保留一张补充材料表格即可，正文只写“验证集冻结、测试场景排除、非全局最优”。
4. 参数敏感性部分应明确区分“选参”和“冻结后的采样率稳健性”，不能把第二阶段描述成重新调参。
5. 不要把 10%/5% 的零实例结果解释为泛化结论；它反映固定绝对阈值在低密度下的限制。

### 4.6 主结果 Table 2：必须整体替换

**原稿问题**

- 原 Table 2 将 RandLA-Net、PointNeXt-L、PointNet2 与 PointGroup 的 Top-Down/NMS/IACH × MeanShift/HDBSCAN/Watershed 组合放在一起。
- 最优结果写成 PointGroup + IACH + MeanShift + ADPV，`F1=0.978`、`mIoUins=0.825`、`MAE=0.429`。
- 当前最终主表没有再按 Top-Down/NMS/IACH 分别列出；PointGroup 只保留 native proposal path，并新增/统一了其他 backbone 与聚类路径。

**当前固定测试集结果**

当前主表文件包含 26 个最终配置：18 个 primary configurations 和 8 个 HDBSCAN configurations。主要结果如下：

| 模型 | 聚类 | Base F1 | ADPV F1 |
|---|---|---:|---:|
| RandLA-Net | Watershed-3D | 0.5914 | 0.8915 |
| RandLA-Net | MeanShift | 0.8473 | **0.9094** |
| PointNet2-RGB | Watershed-3D | 0.5211 | 0.8866 |
| PointNet2-RGB | MeanShift | 0.8473 | 0.8829 |
| PointNeXt-L | Watershed-3D | 0.4527 | 0.7746 |
| PointNeXt-L | MeanShift | 0.6955 | 0.8228 |
| PointGroup | Watershed-3D | 0.4045 | 0.8989 |
| PointGroup | MeanShift | 0.8464 | 0.8646 |
| PointGroup | native | 0.4859 | 0.8904 |

汇总：

- Watershed-3D 四模型平均 F1：0.4924 → 0.8629。
- MeanShift 四模型平均 F1：0.8091 → 0.8699。
- HDBSCAN 四模型平均 F1：0.0493 → 0.8181；这是“严重失败基线的修复”，不是对所有算法的普遍优越性证明。
- 最高固定队列 F1 为 RandLA-Net + MeanShift + ADPV：0.9094。
- PointGroup native F1 从 0.4859 提升到 0.8904。
- HDBSCAN Base 的 F1 范围约 0.0278–0.0581，ADPV 后为 0.7757–0.8450；coverage 从约 0.98%–1.96% 提升到 67.65%–79.41%。

**必须保留的负面结果**

- MeanShift 不是所有场景都提升：
  - PointGroup：cloudR9 −0.2584，cloudR14 −0.0170；
  - PointNet2-RGB：cloudR2 −0.1333，cloudR9 −0.0437；
  - RandLA-Net：cloudR9 −0.0575；
  - PointNeXt-L：cloudR9 −0.0132。
- Watershed-3D 在 RandLA-Net 的 cloudR9 为 tie，在其他三个 backbone 的六个场景均提升。
- 不能写“所有方法、所有场景、所有指标均提升”。

**指标定义要统一**

- P、R、F1、instance mIoU、semantic mIoU 应在每个场景计算后对 6 个测试场景做 macro-average。
- Coverage 应明确为成功匹配的 registry 植株数占 102 的比例。
- Count MAE 为每个场景 `|N_pred−N_gt|` 后对场景求平均。
- Instance mIoU 与 Semantic mIoU 必须分栏，不能合成一个 “mIoU”。
- 建议主表列：`Model, Clustering, Refinement, P, R, F1, Instance mIoU, Semantic mIoU, Coverage, Count MAE`。
- 主表应保留 Base/ADPV 成对行；HDBSCAN 可单列为失败模式修复结果，但不能只挑 ADPV 好的数字。

### 4.7 定性 Figure 6：场景、植株和列都要替换

**原稿**

- 3-plant / 4-plant / 5-plant adhesion 示例。
- 主要比较 RandLA-Net 和 PointGroup 的 Watershed-3D baseline 与 ADPV。
- 原图注重“F1 从 0.500–0.800 掉到 0.0”等旧结论。

**当前最终 Figure 6**

- K1：cloudR12，P001–P003。
- K2：cloudR2，P003–P005。
- K3：cloudR14，P003–P006。
- 列为：GT、RandLA-Net Base、RandLA-Net ADPV、PointGroup Base、PointGroup ADPV。
- 所有场景和植株必须来自固定 6 个测试场景和 102 株 registry。
- 全场景上下文和标注框作为 Supplementary Figure Sx：`fig6_full_scene_annotation_final_025_0985_20261129`。
- 主图文件：`fig6_main_final_025_0985_20261129.pdf/png`。

**论文怎么改**

1. 整段替换原 Figure 6 的叙述和 caption。
2. 不再使用“3/4/5-plant adhesion scenario”作为唯一组织方式；改用 K1/K2/K3 和对应 scene/plant ID。
3. 图注明确 `0.25 m/0.985`、固定 test split、未用于训练/选参。
4. 补充全场景标注图，避免审稿人认为是从完整场景中任意截取的局部示例。
5. 正文应引用逐场景和逐株补充表核查 Figure 6 的对应关系。

### 4.8 Figure 7 与性状比较：改为同株配对

**原稿问题**

- 原稿比较 Base 和 ADPV 时使用不同植株组：coverage 从 86 到 186。
- 原稿报告 R²/RMSE，并据此声称 volume、canopy width 改善。
- 由于 Base/ADPV 样本不同，无法把改善归因于 refinement。

**当前方法**

- 使用完全相同的 `(scene_id, plant_id, gt_instance_id)`。
- 纳入条件：
  1. Base 与 ADPV 均在 IoU≥0.5 下匹配；
  2. 四个性状在两侧均有效；
  3. 两侧点集点数足够。
- 配对样本量：RandLA-Net 50，PointNet2-RGB 45，PointNeXt-L 36，PointGroup 35。
- 102 是 registry 总数，不是配对样本量。
- 统计：配对绝对误差差（ADPV−Base）、bootstrap 95% CI、Wilcoxon 检验、Holm 校正。

**当前结果**

| 模型 | n | Height Δ | Crown Δ | Volume Δ | Compactness Δ |
|---|---:|---:|---:|---:|---:|
| RandLA-Net | 50 | −0.040 [−0.277,+0.209] | −5.292 [−7.933,−2.774]** | −335.893 [−551.525,−151.743]** | −0.002 [−0.003,−0.000] |
| PointNet2-RGB | 45 | −0.038 [−0.270,+0.169] | −4.182 [−6.530,−2.036]** | −129.956 [−272.374,−3.865] | −0.000 [−0.001,+0.001] |
| PointNeXt-L | 36 | +0.167 [−0.125,+0.564] | −5.124 [−7.892,−2.700]** | −163.763 [−325.932,−27.918] | −0.001 [−0.002,+0.000] |
| PointGroup | 35 | +0.074 [−0.089,+0.247] | −4.881 [−7.904,−2.191]* | −331.149 [−656.680,−60.075] | +0.000 [−0.001,+0.001] |

**正确解释**

- 四个 backbone 的冠幅绝对误差均显著下降。
- 株高均不显著。
- 体积仅 RandLA-Net 在 Holm 校正后显著下降；其余方向性下降但不显著。
- 紧凑度均不显著。
- 不能写“所有性状全面提升”。
- 不能把 coverage 86→186 当成同株配对改善；coverage 只能作为匹配数量变化单独报告。
- 配对分析是条件于两侧均匹配的植株，不能声称改善所有 102 株。

**论文怎么改**

1. 删除原 Fig. 7 和 R²/RMSE 旧段落。
2. 用 `fig7_paired_trait_delta.pdf/png` 替换。
3. Methods 写清配对键、纳入/排除标准、统计检验和 Holm 校正。
4. Results 逐性状、逐模型报告；在 Discussion 强调“分割改善不必自动转化为所有性状改善”。
5. `figS_paired_trait_identity` 可作为补充 identity plot，不替代主图。

### 4.9 消融 Table 4：三态设计，不能沿用旧数字

**原稿**

- PointNeXt-L + Watershed-3D：0.562 → 0.838 → 0.840。
- PointGroup：0.599 → 0.944 → 0.963。
- 原稿称 kNN-R 的 F1 增益有限。

**当前三态**

- Base：仅聚类。
- Split only：启用 PCA 拆分，关闭回并和碎片投票。
- Split+merge：启用拆分、回并、碎片投票和 KNN-R，即完整 ADPV。

**当前结果**

| 数据集 | 模型 | 状态 | P | R | F1 | Instance mIoU | Count MAE |
|---|---|---|---:|---:|---:|---:|---:|
| test | PointGroup | Base | 0.4941 | 0.3474 | 0.4045 | 0.7280 | 5.83 |
| test | PointGroup | Split only | 0.7594 | 0.8480 | 0.7986 | 0.7364 | 2.50 |
| test | PointGroup | Split+merge | 0.8876 | 0.9137 | 0.8989 | 0.7410 | 1.33 |
| test | PointNeXt-L | Base | 0.5398 | 0.3921 | 0.4527 | 0.6548 | 5.50 |
| test | PointNeXt-L | Split only | 0.6985 | 0.7367 | 0.7154 | 0.7081 | 1.67 |
| test | PointNeXt-L | Split+merge | 0.7725 | 0.7785 | 0.7746 | 0.7156 | 1.00 |
| val | PointGroup | Base | 0.5333 | 0.3496 | 0.4189 | 0.7338 | 5.75 |
| val | PointGroup | Split only | 0.5872 | 0.6993 | 0.6371 | 0.7124 | 2.75 |
| val | PointGroup | Split+merge | 0.8567 | 0.8378 | 0.8459 | 0.7177 | 1.00 |
| val | PointNeXt-L | Base | 0.4611 | 0.2936 | 0.3576 | 0.6540 | 5.25 |
| val | PointNeXt-L | Split only | 0.6701 | 0.6625 | 0.6649 | 0.7018 | 1.25 |
| val | PointNeXt-L | Split+merge | 0.8395 | 0.7211 | 0.7751 | 0.6949 | 2.25 |

**论文怎么改**

1. 整表替换原 Table 4。
2. 解释“主要增益来自 split-only”：测试集 F1 已从 Base 提升到 0.7154/0.7986。
3. 解释 split+merge 进一步提升 F1 和匹配率，但 validation PointNeXt-L 的 MAE 从 1.25 变差到 2.25，存在指标取舍。
4. 删除“kNN-R 增益有限”的旧结论；当前它在完整测试路径上对 F1 有实质贡献。
5. 同一模型、同一数据集下 semantic mIoU 在三态完全相同，因为语义 backbone 不变；不要把实例变化误写成语义提升。

### 4.10 跨作物：从“泛化证明”降级为“探索性定性证据”

**原稿问题**

- 章节标题为 “Cross-Crop Generalization Performance”。
- 原文称 ADPV “can substantially boost the segmentation performance” 并 “confirm” generalization。
- 当前没有用 maize/rapeseed 做训练、调参或定量模型选择。

**当前定位**

- 仅作为外部跨作物探索性证据。
- 图号改为 Figure 8。
- 不报告“固定队列泛化性能”或“广泛定量泛化”。
- 不能把外部作物图像替换成内部参数敏感性图。

**建议标题**

> Exploratory cross-crop evidence

**建议句式**

> Figure 8 presents qualitative examples on maize and rapeseed. These external-crop samples were not used for training, tuning, checkpoint selection, or fixed-cohort quantitative model selection. They should therefore be interpreted as exploratory evidence of transferability, not as a quantitative generalization claim.

### 4.11 效率：硬件、队列、模型和完整路径全部变化

**原稿**

- NVIDIA RTX 5070 12 GB + AMD Ryzen 7 9700X。
- 14 个 cabbage scenes，约 67K–398K points/scene。
- 3 个 backbones：RandLA-Net、PointGroup、PointNeXt-L。
- Base latency：1453、1292、16542 ms。
- ADPV：92、111、91 ms。
- Overhead：6.3%、8.6%、0.5%。
- FPS decline：5.8%、7.8%、0.6%。
- GPU：5726、773、598 MB。

**当前最终结果**

- NVIDIA GB10。
- 6 个固定测试场景、102 株 registry。
- 4 个 backbones：RandLA-Net、PointNet2-RGB、PointNeXt-L、PointGroup。
- 完整 ADPV 路径包括 PCA splitting、fragment voting、KNN-R reassignment。
- Base/ADPV latency、overhead、FPS 和 GPU 如下：

| 模型 | Base ms | ADPV ms | 增量 ms | 增量比例 | Base FPS | ADPV FPS | GPU 峰值 MB |
|---|---:|---:|---:|---:|---:|---:|---:|
| RandLA-Net | 1505.9 | 1713.5 | 207.6 | 12.46% | 0.820 | 0.739 | 5946 |
| PointNet2-RGB | 1218.4 | 1377.6 | 159.3 | 11.60% | 0.980 | 0.889 | 6287 |
| PointNeXt-L | 2126.5 | 2285.2 | 158.8 | 6.73% | 0.516 | 0.486 | 424 |
| PointGroup | 5057.7 | 5259.6 | 201.9 | 5.52% | 0.559 | 0.519 | 840 |

**论文怎么改**

1. 整段替换原效率分析，不能保留 RTX 5070/14 scenes/3 backbones 的旧描述。
2. 图号从原 Figure 10 改为当前 Figure 9。
3. 摘要和结论写“158.8–207.6 ms/scene，5.52%–12.46%”，不要写“0.5%–8.6% overhead”或“nearly negligible”。
4. GPU 统一用 MB 整数（5946/6287/424/840）或统一用 GB 两位小数（5.81/6.14/0.41/0.82）；不要在同一段混用导致读者误判。
5. 不能把旧硬件的绝对 latency 与新硬件的绝对 latency 直接比较；只比较同一实验内的 relative overhead。

### 4.12 Abstract、Conclusion 和 Discussion 的改写方向

**原稿中不能保留的表述**

- “all baseline models were trained from scratch”
- “uniform Table 1 hyperparameters”
- “F1 rises from 0.108 to 0.780”作为全文主结论
- “best F1=0.978”
- “ADPV consistently improves all metrics”
- “coverage 86→186”作为配对效应
- “cross-crop generalization”作为已证明结论
- “overhead 0.5%–8.6%, nearly negligible”
- “kNN-R yields limited gains”
- “RANSAC-retrained PointGroup is the final model”

**Abstract/Conclusion 应统一为**

- 固定 6 场景、102 株 test registry。
- Watershed-3D 四模型平均 F1 0.4924→0.8629。
- 最优 F1 0.9094（RandLA-Net + MeanShift）。
- HDBSCAN 严重失败被修复，但不主张普适优越性。
- MeanShift 存在明确的场景负增益。
- 同株配对：四模型冠幅均显著改善；株高均不显著；体积仅 RandLA-Net 显著；紧凑度均不显著。
- 完整 ADPV 增量 158.8–207.6 ms/scene，相对 overhead 5.52%–12.46%。
- 结论限定在固定 cabbage cohort、特定测试场景、可用配对样本和已验证性状。

**Discussion 必须新增的限制**

1. 只有一个采集区域，6 个测试场景不能代表广泛田间泛化。
2. checkpoint 来源不完全一致，不能用“统一训练”描述公平性。
3. 配对性状只在 Base/ADPV 均匹配的植株上进行，不能外推到所有 102 株。
4. 低采样率下固定绝对阈值会造成实例全过滤，属于流水线限制。
5. 跨作物仅为定性探索，定量外推仍需独立数据。
6. ADPV 对 MeanShift 有场景负增益，应解释失败条件而不是隐藏。
7. 参数只在 4 个验证场景选一次，不是逐模型/逐指标全局最优。

## 5. 表格编号与替换建议

原稿只有 Table 1–4；当前修订材料使用 Table 2/3/4/6 的编号，因此必须统一完整稿的表格体系。

| 原编号/内容 | 当前应如何处理 |
|---|---|
| 原 Table 1：统一训练超参数 | 删除主文统一表；改为 Supplementary Table Sx 的 per-backbone training/checkpoint protocol |
| 原 Table 2：旧主结果 | 用固定队列 Table 2 替换；主文至少保留 Base/ADPV 成对行，HDBSCAN可单列失败修复结果 |
| 原 Table 3：旧参数敏感性 | 删除主文旧表；如需要，放 Supplement 的 25 组验证结果，不进入主结论 |
| 原 Table 4：旧消融 | 用三态受控消融 Table 4 替换 |
| 当前 Table 5 是否存在 | 必须核对完整稿；当前修订摘录引用 Table 6 效率，但没有看到 Table 5 的主文定义。若无 Table 5，应把效率表重编号为 Table 5 |
| 当前 Table 6：效率 | 若保留 Table 6，必须确保完整稿中 Table 5 存在且有正文引用；否则改号为 Table 5 并更新摘要/正文 |

建议最终编号方案之一：

- Table 1：固定数据集、13/4/6 split、6 个测试场景和 102 株 registry；
- Table 2：固定测试集主结果（26 configurations 或 18 primary + HDBSCAN 附表）；
- Table 3：同株配对性状；
- Table 4：三态消融；
- Table 5：效率；
- 参数选择网格放 Supplementary Table Sx。

如果期刊不允许 Table 1 占版面，则至少保留 Table 2/3/4/5 连续编号，并把 split/registry 放 Methods 和 Supplement。

## 6. 图片编号与替换建议

| 原图 | 当前材料 | 修改动作 |
|---|---|---|
| Figure 1 | 采集地点/无人机 | 保留；只校正坐标、地区和采集描述 |
| Figure 2 | SOR→去地预处理 | 保留；校正 RANSAC 双阈值和流程顺序 |
| Figure 3 | ADPV 总流程 | 保留；统一参数名和 `min_peak_dist_m` 术语 |
| Figure 4 | DPVIS 世界/局部坐标与密度曲线 | 保留概念图；如公式从 Eq. 8 改为常数阈值，检查图中是否仍有旧阈值标注 |
| Figure 5 | kNN-R 前后点云 | 保留概念图；更新 fragment/KNN 阈值和 caption |
| 原 Figure 6 | 3/4/5-plant Watershed 定性 | 替换为 K1/K2/K3 的 GT、RandLA Base/ADPV、PointGroup Base/ADPV；补充全场景标注图 |
| 原 Figure 7 | 不同植株组 R²/RMSE | 替换为同株配对绝对误差差值和 95% CI |
| 原 Figure 8 | 参数敏感性热图 | 不进入主图序；改放 Supplement 或内部审计材料 |
| 原 Figure 9 | 跨作物定性 | 顺延为当前 Figure 8，标题改为 exploratory cross-crop evidence |
| 原 Figure 10 | 旧效率 | 顺延为当前 Figure 9；使用固定测试集/GB10/四 backbone/完整 ADPV 数据 |
| 新增 Supplementary Figure Sx | 全场景上下文与粘连区域标注 | 放补充材料，支撑 Figure 6 的场景—植株—裁剪框对应关系 |

## 7. 可直接使用的英文替换段落

### 7.1 Methods：固定划分与 registry

> The field point cloud was divided into 23 spatially contiguous sub-regions containing 365 manually annotated cabbage plants. A fixed scene-level split was applied: 13 training scenes (203 plants), four validation scenes (60 plants), and six test scenes (102 plants). The test scenes were cloudR2, cloudR5, cloudR9, cloudR12, cloudR14, and cloudR18. No scene occurred in more than one split, and all plants within a scene were assigned to the same split. A 102-plant test registry and a 2,652-row scene–plant–method–metric table are provided as Supplementary Data. The test scenes were used only for final evaluation and did not contribute to checkpoint selection or ADPV parameter selection.

### 7.2 Methods：预处理阈值

> Ground removal used RANSAC plane fitting with a fitting inlier threshold of 0.015 m and a ground-removal distance threshold of 0.025 m. The two thresholds are distinct: the former controls plane estimation, whereas the latter determines which points are removed. SOR retained k=10 and sigma=3.5, and voxelization used a 0.005 m voxel size.

### 7.3 Methods：ADPV 参数边界

> ADPV used a minimum inter-peak spacing and minimum cluster extent of 0.25 m and a relative valley-depth threshold of 0.985. At this operating point, the original length-dependent threshold reduced to the same constant value because max(0.985, 0.98)=0.985. The method is therefore reported with a single frozen threshold rather than a length-dependent threshold. The value 0.25/0.985 was selected on four validation scenes using a prespecified 5 × 5 grid and pooled instance F1 across PointNeXt-L and PointGroup; test scenes were excluded from the grid.

### 7.4 Results：主结果限定

> On the fixed six-scene, 102-plant test cohort, the highest instance F1 was 0.9094 for RandLA-Net with MeanShift and ADPV. Under Watershed-3D, the four-model mean F1 increased from 0.4924 to 0.8629. HDBSCAN changed from a severely failing baseline to a usable one, but this is reported as repair of a failure mode rather than evidence of universal superiority. MeanShift produced negative scene-level changes on cloudR9 for PointGroup, PointNet2-RGB, RandLA-Net, and PointNeXt-L, as well as additional negative changes on cloudR14 and cloudR2. These cases are retained in the Results.

### 7.5 Results：配对性状

> Trait comparisons were performed on identical `(scene_id, plant_id, gt_instance_id)` records under Base and ADPV. The paired sample sizes were 50, 45, 36, and 35 plants for RandLA-Net, PointNet2-RGB, PointNeXt-L, and PointGroup, respectively. Crown-diameter error decreased significantly for all four backbones. Height error did not change significantly. Volume error decreased significantly only for RandLA-Net after Holm correction, and compactness did not change significantly for any backbone. These results show a consistent crown-width benefit but do not support a claim of uniform trait improvement.

### 7.6 Results：跨作物与效率

> Across maize and rapeseed samples, the density-based concept produced qualitatively plausible separations; however, these external-crop samples were not used for training, tuning, or quantitative selection and therefore constitute exploratory evidence only. On the fixed cabbage test cohort, the complete ADPV path added 158.8–207.6 ms per scene, corresponding to 5.52%–12.46% of end-to-end latency on the NVIDIA GB10 system.

## 8. 不应保留的原稿表述清单

以下句子或同类表述应在最终稿中删除或改写：

1. “randomly partitioned into training, validation and test sets”
2. “balanced distribution across the three datasets”
3. “all baseline models were trained from scratch”
4. “without modifying parameter configurations”
5. “the core hyperparameters are summarized in Table 1”作为所有模型统一配置
6. “Lvalley=0.35 m and theta0=0.90 were optimal”
7. Eq. (8) 继续暗示 `L>0.60` 会触发不同的有效阈值
8. “theta_n=1500 and theta_L=0.15 m”作为当前 KNN-R 最终阈值
9. “F1=0.978”及其所有旧结果推导
10. “PointGroup IACH is the overall best configuration”而未提供当前固定队列 IACH 重跑
11. “coverage increased from 86 to 186”用于证明配对性状改善
12. “ADPV consistently improves all metrics”
13. “kNN-R yields limited F1 gains”
14. “Cross-Crop Generalization Performance”作为已证明结论
15. “substantially boost”/“confirm generalization”用于外部作物定性图
16. “overhead 0.5%–8.6% and nearly negligible”作为当前效率结论
17. 将 RANSAC-retrained PointGroup checkpoint 写成最终模型
18. 把 102 写成每个模型的配对样本量

## 9. 投稿前一致性检查清单

### 数据与方法

- [ ] Abstract、Methods、Results 中都写固定的 13/4/6 和 203/60/102。
- [ ] 6 个 test scenes 在正文、补充材料和图表中完全一致。
- [ ] test registry 为 102 行；scene–plant–method–metric 表为 2,652 行。
- [ ] 说明同一 scene 不跨 split，test 不参与 checkpoint/参数选择。
- [ ] RANSAC 写作 `fit=0.015 m`、`remove=0.025 m`，不再只写一个 0.025。
- [ ] 删除统一 scratch training 和统一 Table 1。
- [ ] PointGroup/PointNet2-RGB 的保留 checkpoint 明确披露。
- [ ] ADPV 参数统一为 `0.25 m/0.985`。
- [ ] Eq. (8) 的 `max(theta0,0.98)` 已删除或解释为在 0.985 下等价。
- [ ] KNN-R 参数已从 1500/0.15 更新为当前配置，并给出 500/3000/0.20/2000 的关系。

### 结果与统计

- [ ] Table 2 使用固定测试队列，P/R/F1/mIoU 为六场景 macro-average。
- [ ] Instance mIoU 与 Semantic mIoU 分列。
- [ ] Coverage 定义为匹配 registry 植株/102。
- [ ] HDBSCAN 写成严重失败基线修复，不写成普适优势。
- [ ] MeanShift 负增益场景全部保留。
- [ ] Table 3/Fig. 7 使用同株配对，n=50/45/36/35。
- [ ] 性状统计包含差值、bootstrap 95% CI、Holm 校正 p 值。
- [ ] Height、Volume、Compactness 的不显著结果已写入正文。
- [ ] Table 4 使用 Base / Split only / Split+merge 三态，validation 与 test 都报告。
- [ ] 不再声称 kNN-R 只有有限 F1 增益。
- [ ] 跨作物章节只作 exploratory evidence。
- [ ] 效率数值统一为 158.8–207.6 ms、5.52%–12.46%、GB10、四 backbone、完整 ADPV。
- [ ] GPU 单位全稿统一（推荐 MB：5946/6287/424/840）。

### 图表与编号

- [ ] Figure 6 使用 cloudR12/cloudR2/cloudR14 的 K1/K2/K3 和正确 plant IDs。
- [ ] Figure 6 的 GT、RandLA Base/ADPV、PointGroup Base/ADPV 列顺序正确。
- [ ] Supplementary Figure Sx 提供全场景上下文和裁剪框。
- [ ] Figure 7 已替换为 paired trait delta。
- [ ] Figure 8 已改为跨作物探索性图。
- [ ] Figure 9 已改为当前固定测试集效率图。
- [ ] 旧参数敏感性图不再占用主图编号。
- [ ] Table 5/Table 6 编号不存在跳号或错误引用。
- [ ] 所有 caption 中不再出现旧数值、旧硬件或旧训练配置。

### 投稿材料

- [ ] Cover letter 写明前稿编号 COMPAG-D-26-10878。
- [ ] Cover letter 逐条说明固定测试队列和同株配对性状修改。
- [ ] Response to Editor 不把争论性回复代替新稿修改。
- [ ] Supplementary Data 包含 test registry、2,652 行映射、scene/plant gain、配对性状原始表、三态消融和效率原始结果。
- [ ] 代码、配置、checkpoint 路径与最终表格的来源一致。

## 10. 权威文件与校验信息

### 原论文与提取文本

- 原 PDF：`C:\Users\steve\Desktop\main.pdf`
- SHA256：`5544672441BD44D7273258DC413743FA4FE633267078D458A89D1742BB5A3047`
- 带页码提取文本：`docs/main_paper_extracted.txt`

### 当前实验主结果

- `revision_data/final_v6_ransac/main_unified_final_025_0985_20261129/main_results_for_report.csv`
- SHA256：`57B0C26DCAA5D99BC55AF4AA2F04C7F4E6D861A28524414F1C0773F5472575DE`
- `revision_data/final_v6_ransac/main_unified_final_025_0985_20261129/scene_method_metrics.csv`
- `revision_data/final_v6_ransac/main_unified_final_025_0985_20261129/scene_plant_method_metrics.csv`
- 映射表 SHA256：`70DAA678E547348DB6150416445E1B96F57C94F736E4B8E2EE0745F613F9444B`
- `revision_data/final_v6_ransac/main_unified_final_025_0985_20261129/plant_gain_table.csv`
- `revision_data/final_v6_ransac/main_unified_final_025_0985_20261129/PARAMETER_FREEZE_MANIFEST.json`

### 当前主表与用于写作的表

- `revision_data/final_v6_ransac/manuscript_tables_final_20261129/Table2_main_results.csv`
- SHA256：`92384C0171353781AAD0F9BF1D46743CB107992BA7F2038FDF698CE0B7E7F1E2`
- `revision_data/final_v6_ransac/manuscript_tables_final_20261129/Table3_paired_traits.csv`
- SHA256：`613A342D7B75C5962ED2ABAB4953F7B3D1999A130B1BCB616D558665F5A30DA7`
- `revision_data/final_v6_ransac/manuscript_tables_final_20261129/Table4_ablation.csv`
- SHA256：`BC31F3BA71EABB4B41C53514FD69DA4A581BCB813F8DD9BCB36CABBCDD71A4E8`
- `revision_data/final_v6_ransac/manuscript_tables_final_20261129/Table6_efficiency.csv`

### 划分、配置和图表

- `revision_data/splits/paper_split_v2.json`
- SHA256：`99B5F0ABB67076699A6EA1EA97A3A46AA1D1D58AED0207AF429B45F111608EAF`
- `revision_data/splits/test_plant_registry.csv`
- `revision_data/final_v6_ransac/configs/final_025_0985/FINAL_CONFIG_MANIFEST.csv`
- `revision_data/final_v6_ransac/configs/final_025_0985/manifest_main_18.json`
- `revision_data/final_v6_ransac/figures/PAPER_FIGURE_INDEX.md`
- `revision_data/final_v6_ransac/figures/fig6_main_final_025_0985_20261129.pdf/png`
- `revision_data/final_v6_ransac/figures/fig6_full_scene_annotation_final_025_0985_20261129.pdf/png`
- `revision_data/final_v6_ransac/figures/fig7_paired_trait_delta.pdf/png`
- `revision_data/final_v6_ransac/figures/fig10_efficiency_fixed_test_20261129.pdf/png`
- `revision_data/final_v6_ransac/figures/figS_paired_trait_identity.pdf/png`

### 当前修订文字与文档

- `docs/COMPAG-D-26-10878_Revised_Manuscript_Text.md`
- `docs/COMPAG-D-26-10878_Fixed_Cohort_Results_CN.md`
- `docs/COMPAG-D-26-10878_Parameter_Selection_CN.md`
- `docs/COMPAG-D-26-10878_Hyperparameter_Experiment_Change_Audit_CN.md`
- `docs/COMPAG-D-26-10878_Figure_Audit.md`

## 11. 最终判断

当前实验与材料已经足以支撑“固定测试队列 + 同株配对性状”的修回叙述，但原论文正文本身尚未完成与当前结果同步。最关键的稿件修改不是补一句说明，而是：

1. 重写数据划分与泄漏控制；
2. 重写 checkpoint/训练配置；
3. 重写 ADPV 参数、Eq. (8) 和 KNN-R 阈值；
4. 整表替换主结果和消融；
5. 整图替换 Figure 6/7/9；
6. 删除旧 F1=0.978、86→186、跨作物泛化和近乎零开销等表述；
7. 在 Abstract、Results、Discussion、Conclusion 和 Cover letter 中使用同一套固定队列口径。

完成以上修改后，论文才与当前实验数据真正一致，才能回应编辑关于“测试场景不统一”和“refinement 前后植株组不同”的两项核心意见。
