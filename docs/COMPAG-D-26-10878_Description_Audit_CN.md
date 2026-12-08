# main(1).pdf 描述性错误专项核查

核查日期：2026-12-07  
核查对象：`C:\Users\steve\Documents\xwechat_files\wxid_83ej38p1baxo22_031e\msg\file\2026-12\main(1).pdf`  
核查原则：**只处理论文描述、术语、图文对应、方法-结果口径和过度结论；不重跑实验，不重算整表。**

## 0. 结论

本次共标注 **40 处**：P0 7 处、P1 23 处、P2 10 处。

最重要的原则是先改“说法”，不要因为文字问题去重跑全部实验。当前大多数表述错误属于以下四类：

1. 方法与最终实验协议不一致，例如 `randomly partitioned`、`all baseline models trained from scratch`；
2. 配置名称缺失或混用，例如 PointGroup 最后一行未标 `NMS + WG (native)`；
3. 图文不一致，例如正文说 Figure 7 是带 `y=x`、线性拟合和 R² 的散点图，但实际是配对点线图；
4. 结论超出固定六场景/102 株队列，尤其是 cross-crop 和 high-throughput 的表述。

数据方面只建议处理两个低成本单格问题：`cloudR2=8`、PointNet2-RGB MeanShift ADPV recall `0.8725`；其余表格数值不建议在本轮改动。

## 1. 最小改动策略

### 1.1 Table 5 推荐保留数值、改标签

当前 Table 5 的 PointGroup 数值 `0.4941/0.3474/0.4045/0.7280/5.83 → 0.7594/0.8480/0.7986/0.7364/2.50 → 0.8876/0.9137/0.8989/0.7410/1.33` 实际对应 **PointGroup + Watershed-3D hybrid**。若不想替换整张消融表，最省改法是：

- 把 Table 5 的 PointGroup 行统一标成 `PointGroup + Watershed-3D hybrid`；
- 把它视为与 Table 2 的 `PointGroup Watershed-3D` 行配对的组件消融；
- 不把它写成 `PointGroup NMS + WG`，也不要把它和主表最后一行的 `NMS + WG (native)` 混用。

这样数值全部保留，Table 5、Table 2 的 Watershed 行和正文配置仍能对上。

### 1.2 Table 4 可保留当前数值

如果本轮不改 Table 4 数据，则保留当前 Table 4 与第 19–20 页相应区间文字即可；只补最后一行标签 `NMS + WG (native)`，并把“confirm robustness and generality”改成描述性总结。若以后替换 Table 4 为最终逐株汇总，再成组更新正文中的 recovered/lost 范围。不要只改正文而不改表。

### 1.3 效率段不要把 PointGroup 写成 NMS + WG

效率源文件的 PointGroup 配置为 `pointgroup_watershed_adpv_v6.yaml`。若数据不变，效率段应写 **PointGroup + Watershed-3D**；只有重新测量 NMS + WG efficiency 后才能改标签。

## 2. 描述性错误总表

| 编号 | 页 | 级别 | 类型 | 位置/原文锚点 | 问题 | 建议改法 |
|---:|---:|---|---|---|---|---|
| 01 | p1 | P2 | 表述边界 | `offers a reliable`；`high-precision`；`high-throughput` | 把固定队列上的结果写成可靠的高精度、高通量表型解决方案，超出证据范围。 | 改为：These results support ADPV as a practical refinement step within the evaluated cohort and motivate further assessment for single-plant phenotyping. 删除 reliable/high-precision/high-throughput 的已实现含义。 |
| 02 | p3 | P2 | 表述边界 | `robust instance refinement mechanism`；`accurately rectify` | 贡献段把方法目标写成已经验证的 robust/accurate，容易被审稿人认为结论先行。 | 改为：We introduce an instance refinement mechanism that combines DPVIS with kNN-R to reduce under-segmentation and fragmentation in dense cabbage scenes. |
| 03 | p4 | P2 | 表述边界 | `support its robustness for high-throughput phenotyping` | 仅在一个甘蓝队列上评价，不能据此宣称支持高通量表型。 | 改为：These results support further evaluation of ADPV for downstream phenotyping of densely planted crops. |
| 04 | p5 | P1 | 方法一致性 | `randomly partitioned` | 这里写随机划分，但后文和最终协议均写 scene-level fixed split；读者会认为每次运行重新划分。 | 改为：The annotated samples were partitioned at the scene level into 13 training, 4 validation, and 6 test sub-regions (203/60/102 plants), with no scene shared across subsets. |
| 05 | p7 | P2 | 方法一致性 | `threshold ε was set to 0.025 m` | 0.025 m 是地面点移除距离；RANSAC 平面拟合阈值另有 0.015 m。当前写法把两个阈值混成一个 ε。 | 改为：The RANSAC plane-fitting threshold was 0.015 m, and points within 0.025 m of the fitted plane were removed as ground. |
| 06 | p10 | P1 | 方法一致性 | `form distinct peaks`；`natural segmentation boundaries` | 这里断言不同植株一定形成可分离峰；Discussion 又承认密度曲线可能变成平台并导致谷检测失败，前后矛盾。 | 改为：When the projected density profile contains separable peaks satisfying the valley criterion, the intervening valley is used as a candidate boundary; otherwise the recursive split is not applied. |
| 07 | p14 | P1 | 术语错误 | `This strategy effectively` | kNN-R 处理的是碎片和噪点，通常属于过分割/边界断裂，不是 under-segmentation；术语方向写反。 | 改为：This strategy merges scattered peripheral fragments back into their corresponding predicted plants, reducing fragmentation caused by over-segmentation and noisy boundaries. |
| 08 | p14 | P2 | 表述边界 | `forming a single, continuous, and complete point cloud set` | ADPV 不能恢复被遮挡的表面，也不能保证得到 complete point cloud。 | 改为：forming a single predicted point set for each matched cabbage instance; this does not imply recovery of occluded surfaces. |
| 09 | p14 | P0 | 方法一致性 | `all baseline models` | 最终主结果不是所有模型都从头训练：RandLA-Net 和 PointNeXt-L 重训，PointNet2-RGB 与 PointGroup 保留原 checkpoint。 | 改为：All methods were evaluated on the same fixed test cohort. RandLA-Net and PointNeXt-L were retrained on the RANSAC-filtered training data, whereas PointNet2-RGB and PointGroup retained their original checkpoints. |
| 10 | p14 | P1 | 版本一致性 | `NVIDIA GeForce RTX 5070`；`PyTorch 2.11` | 最终固定测试集效率和主结果是 NVIDIA GB10；当前句子把训练/评价/旧工作站环境混在一起。PyTorch 2.11 也需用实际环境日志核实。 | 拆成两句：模型训练与开发环境按实际工作站填写；最终固定队列评价和效率测量使用 NVIDIA GB10。PyTorch 版本仅写有日志支持的版本。 |
| 11 | p14 | P0 | 内部算术 | `9 plants` | cloudR2 正确为 8 株。按当前 9 株计算，总计 103，与固定测试集 102 矛盾。 | cloudR2 (9 plants) 改为 cloudR2 (8 plants)。这是必须改的单数字，不需要重跑实验。 |
| 12 | p15 | P1 | 方法一致性 | `Key hyperparameters used in the training phase` | 四个模型是混合 checkpoint 口径，不能用一张统一训练表暗示所有模型都按同一流程重训。 | 表题改为：Representative training hyperparameters for the retrained backbones. Per-backbone checkpoint and training protocols are provided in Supplementary Table Sx. |
| 13 | p16 | P1 | 术语一致性 | `PointNet++` | 实际配置和结果文件使用 PointNet2-RGB；PointNet++ 是网络族名称，不是本文具体 baseline。 | 第一次出现写 PointNet2-RGB (RGB variant of PointNet++), 后文统一 PointNet2-RGB。 |
| 14 | p16 | P0 | 单格数值 | `0.8699` | 最终 CSV 为 0.872478，四舍五入应为 0.8725；当前 0.8699 是旧值。 | Table 2 中 0.8699 改为 0.8725；不涉及其他表格数值。 |
| 15 | p16 | P1 | 标签缺失 | `0.5935` | 0.5935/0.4154/0.4859/0.7570/5.67 这一行是 PointGroup NMS + WG (native)，不是普通 PointGroup 聚类行。 | 补上 Setting 标签：PointGroup NMS + WG (native)。数值不变。 |
| 16 | p17 | P2 | 术语一致性 | `13 model-clustering combinations` | 13 个配置中包含 PointGroup NMS + WG (native)，它不是外部 clustering 配置。 | 改为：13 baseline configurations，后文用 configuration 而非 model-clustering combination。 |
| 17 | p17 | P1 | 方法一致性 | `downstream clustering algorithm` | PointGroup 并非所有行都再做下游 clustering；主表最后一行是 NMS+WG native，只在未分配语义前景点上做 Watershed gap completion。 | 改为：PointGroup was evaluated with MeanShift, HDBSCAN, and Watershed-3D, plus a native NMS + WG configuration. NMS + WG applies Watershed-3D gap completion only to semantic-foreground points left unassigned after proposal selection. |
| 18 | p17 | P0 | 单格数值 | `recall gains of 0.073` | PointNet2-RGB MeanShift recall 为 0.7970→0.8725，增益约 0.075，不是 0.073。 | 0.073 改为 0.075。 |
| 19 | p18 | P1 | 结果解读 | `relative gains` | HDBSCAN 的相对/绝对增益更大，不能写 PointGroup 有 largest relative gains；同时 0.405 与 0.486 对应的配置顺序写反。 | 改为：Among the non-HDBSCAN configurations, PointGroup + Watershed-3D improved F1 from 0.4045 to 0.8989 (+0.4944), and PointGroup NMS + WG improved from 0.4859 to 0.8904 (+0.4045). |
| 20 | p19 | P1 | 标签缺失 | `The PointGroup setting likewise improves` | Table 3 最后一行没有 Setting 标签，正文的 The PointGroup setting 指代不明。 | Table 3 补 Setting: PointGroup NMS + WG (native)。正文改为：The PointGroup NMS + WG (native) setting likewise improved F1 in all six test scenes. |
| 21 | p19 | P2 | 拼写 | `cloudyR9` | 固定测试场景名为 cloudR9，不是 cloudyR9。 | cloudyR9 改为 cloudR9。 |
| 22 | p19 | P2 | 结果表述 | `Among the six scenes where MeanShift decreases` | 实际是 6 个 model-scene 负增益案例，不是 6 个场景，且 cloudR9 重复出现。 | 改为：Among the six model-scene cases with negative ΔF1 under MeanShift, cloudR9 accounts for four; the remaining two occur in cloudR2 and cloudR14. |
| 23 | p20 | P1 | 表述边界 | `confirm the robustness and generality` | 只有固定六场景/102 株，且 MeanShift 存在负场景；不能由此 confirm robustness and generality。 | 改为：These analyses show that most gains arise from recovering previously missed plants. HDBSCAN and Watershed-3D are generally scene-consistent, whereas MeanShift remains scene-dependent; these results do not establish generality beyond the fixed cohort. |
| 24 | p20 | P1 | 标签缺失 | `Instance-level attribution` | PointGroup 最后一行是 NMS + WG (native)，不是普通 PointGroup 行。 | 在 Table 4 最后一行补 Setting: NMS + WG (native)。若保留当前表数据，正文其余数值保持不变。 |
| 25 | p23 | P0 | 图文不符 | `scatter plots only for the 16`；`linear fit line` | 正文说 scatter plots、y=x、linear fit、R²、RMSE，但实际 Figure 7 是配对点线图，左图是相对绝对误差，右图是同一 16 株的 Base/ADPV 体积配对。 | 改为：Figure 7 presents paired dot-and-line plots for the same 16 modified plants. The left panel compares relative absolute errors across traits, and the right panel connects Base and ADPV volume estimates for each plant. |
| 26 | p23 | P2 | 统计表述 | `most significant improvements` | 这里没有给出显著性检验，不能写 most significant improvements。 | 改为：largest descriptive reductions in mean relative absolute error，除非同时报告配对检验和校正 p 值。 |
| 27 | p24 | P1 | 结果解读 | `likely because` | 没有机制实验或分层分析支持“更多困难样本导致株高误差上升”这一解释。 | 删除该因果解释，改写为：Height error did not improve in this subset; no significant treatment effect was detected, so we do not attribute the change to a specific mechanism. |
| 28 | p24 | P2 | 表述边界 | `providing reliable` | 本图只支持同一小样本的表型误差比较，不支持已验证的高通量应用。 | 改为：indicating potential value for downstream phenotyping in this cohort. |
| 29 | p25 | P1 | 条件缺失 | `Counting error is lower at 0.20`；`0.8750` | MAE 0.8750 对应 0.20/0.990；在 0.20/0.985 时 MAE 为 1.3750，不能把 0.8750 写成所有 0.20 设置的结果。 | 改为：At Lvalley = 0.20 m, the lowest MAE (0.8750) occurred at θ0 = 0.990; at the selected θ0 = 0.985, MAE was 1.3750. The selected 0.25/0.985 configuration had MAE 1.6250. |
| 30 | p26 | P0 | 配置标签 | `0.4941` | 这组 0.4941/0.3474/0.4045/0.7280/5.83 对应 PointGroup Watershed-3D hybrid，不是 NMS + WG。最省改法的做法是保留数值、改标签。 | Table 5 PointGroup 部分统一标为 PointGroup + Watershed-3D hybrid。这样与 Table 2 的 Watershed-3D 行严格对应，不需要重跑或替换数值。若坚持写 NMS+WG，则必须整行替换。 |
| 31 | p26 | P1 | 方法一致性 | `for the PointGroup` | 应明确是 Watershed-3D hybrid；否则读者会误以为这是主表最后的 NMS + WG 行。 | 改为：For the PointGroup + Watershed-3D hybrid baseline, semantic predictions merged neighbouring plants ... |
| 32 | p27 | P1 | 表述边界 | `generalization capabilities` | 两个模型上的模块增益不足以证明 strong generalization capabilities。 | 改为：These consistent gains on the two evaluated configurations support the compatibility of DPVIS and kNN-R within the fixed cohort, but do not establish broad generalization. |
| 33 | p27 | P1 | 表述边界 | `Cross-Crop Generalization Performance` | 跨作物材料只有定性示例，未纳入固定队列，也未做定量选择。 | 标题改为 Exploratory Cross-Crop Qualitative Evaluation。 |
| 34 | p27 | P1 | 表述边界 | `These results indicate that ADPV improves` | 当前跨作物图只能说明示例中的定性可分离性，不能证明 ADPV improves existing models generally。 | 改为：These selected examples suggest that ADPV may separate individual plants in the external samples; they are not quantitative evidence of cross-crop generalization. |
| 35 | p28 | P1 | 配置标签 | `four backbone-based configurations` | 应写四个 baseline，并明确 PointGroup 实测文件对应 Watershed-3D 配置，不是 NMS+WG。 | 改为：using RandLA-Net, PointNet2-RGB, PointNeXt-L, and PointGroup + Watershed-3D as four baseline configurations. |
| 36 | p28 | P1 | 结果表述 | `from 0.980 to`；`from 0.820 to`；`from 0.559 to`；`from 0.516 to` | 四个数值没有逐项说明，读者无法知道哪个值属于哪个模型。 | 逐项写：RandLA-Net 0.820→0.739; PointNet2-RGB 0.980→0.889; PointNeXt-L 0.516→0.486; PointGroup 0.559→0.519 FPS. |
| 37 | p29 | P1 | 术语一致性 | `PointNet++` | 与主表一致应使用 PointNet2-RGB。 | PointNet++ 改为 PointNet2-RGB。 |
| 38 | p29 | P1 | 表述边界 | `experimental results demonstrate`；`substantial performance improvements` | 固定队列内也存在场景级负增益和不同指标的非一致变化，不能写 consistently achieves substantial improvements over existing baselines。 | 改为：Within the fixed test cohort, ADPV improved F1 for all 13 evaluated configurations, although the magnitude and direction of individual-metric changes varied by scene and configuration. |
| 39 | p31 | P0 | 结论错误 | `all segmentation metrics` | 并非所有指标都提高：两个 MeanShift 配置 precision 下降；株高不显著，体积/紧凑度模型依赖。 | 改为：F1 improved for all 13 evaluated configurations and counting MAE decreased, whereas precision declined in two MeanShift configurations and trait-level effects were metric-dependent. |
| 40 | p31 | P1 | 表述边界 | `generalization capability` | 只有一个采集区域；跨作物证据为定性探索，不能写 strong generalization capability。 | 改为：ADPV showed promising transfer in exploratory cross-crop examples; broad field and cross-crop generalization remains to be established. |

## 3. 可直接替换的重点段落

### 3.1 实验设置（p14）

> All methods were evaluated on the same fixed test cohort. RandLA-Net and PointNeXt-L were retrained on the RANSAC-filtered training data, whereas PointNet2-RGB and PointGroup retained their original checkpoints. Model training/development and final fixed-cohort evaluation used the hardware environments reported in Supplementary Table Sx; final efficiency measurements were obtained on an NVIDIA GB10 system.

### 3.2 PointGroup 配置说明（p17）

> PointGroup was evaluated with MeanShift, HDBSCAN, and Watershed-3D, plus a native NMS + WG configuration. NMS + WG denotes NMS-selected native PointGroup proposals followed by Watershed-3D gap completion only for semantic-foreground cabbage points left unassigned after proposal selection.

### 3.3 Figure 7 图型说明（p23）

> Figure 7 presents paired dot-and-line plots for the same 16 modified plants. The left panel compares the relative absolute errors of the four traits before and after ADPV, and the right panel connects the Base and ADPV volume estimates for each plant.

### 3.4 参数敏感性 MAE 条件（p25）

> At Lvalley = 0.20 m, the lowest MAE (0.8750) occurred at θ0 = 0.990; at the selected θ0 = 0.985, MAE was 1.3750. The selected 0.25/0.985 configuration had MAE 1.6250.

### 3.5 跨作物段落（p27）

> Exploratory Cross-Crop Qualitative Evaluation. These selected examples suggest that ADPV may separate individual plants in the external maize and rapeseed samples. They are not quantitative evidence of cross-crop generalization, and no external sample was used for training, tuning, or fixed-cohort model selection.

### 3.6 效率段（p28–p29）

> We evaluated RandLA-Net, PointNet2-RGB, PointNeXt-L, and PointGroup + Watershed-3D as four baseline configurations. The FPS changes were RandLA-Net 0.820→0.739, PointNet2-RGB 0.980→0.889, PointNeXt-L 0.516→0.486, and PointGroup 0.559→0.519.

### 3.7 结论（p31）

> F1 improved for all 13 evaluated configurations and counting MAE decreased, whereas precision declined in two MeanShift configurations and trait-level effects were metric-dependent. These findings support ADPV as a practical refinement step within the fixed six-scene, 102-plant cohort. Exploratory cross-crop examples were qualitative only; broad field and cross-crop generalization remains to be established.

## 4. 不建议在本轮改动的数据项

- **Table 4 的 recovered/lost/ΔIoU 范围**：当前正文与当前表内部一致。若不改表，不要单独改正文；若以后换表，再整段同步。
- **Table 5 的 PointGroup 三行数值**：推荐改标签为 Watershed-3D hybrid，不替换数值。
- **效率数值**：不重测；只把模型-数值对应关系写清楚，并明确 PointGroup 为 Watershed-3D。
- **不动任何主结果数值**，除 `cloudR2=8` 和 PointNet2-RGB recall `0.8725` 两个明显内部矛盾/单格旧值。
## 5. 批注版 PDF

- 文件：`E:\Cabbage\revision_data\final_v6_ransac\manuscript_audit_20261207\description_only_20261207\main1_description_marked_CN_v3.pdf`
- 原始 PDF 共 37 页；逐处标注 40 处（P0 7 处、P1 23 处、P2 10 处）。
- 标记颜色：红色 = P0（必须修正），橙色 = P1（版本/可复核性），蓝色 = P2（措辞/编号）。
- 页边两位数字与文末“批注说明”页的编号一一对应。
- 整图或整表需要替换时，额外使用同等级彩色边框圈出。
- 原始 PDF 未被修改；批注版另存为上述文件。

- 图片兼容版：`E:\Cabbage\revision_data\final_v6_ransac\manuscript_audit_20261207\description_only_20261207\main1_description_marked_CN_v3_compatible.pdf`
- 兼容版仅将中文批注附录栅格化，原论文 37 页内容保持不变。
