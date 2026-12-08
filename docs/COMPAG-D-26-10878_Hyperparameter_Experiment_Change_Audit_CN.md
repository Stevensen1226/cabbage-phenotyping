# COMPAG-D-26-10878 超参实验版本差异与论文写作说明

> **用途：内部修订说明。** 本文件用于解释新旧超参实验、新旧主结果之间的联系，不作为论文正文中的实验图或主结果表。
>
> - 前稿编号：**COMPAG-D-26-10878**
> - 当前最终工作点：`min_peak_dist_m = 0.25 m`，`valley_depth_rel = 0.985`
> - 核对日期：2026-12-02
> - 结论口径：固定测试集不变；25 组验证选参的原始记录不变；旧工作点 `0.30/0.90` 下的主结果已被 `0.25/0.985` 的一次性统一评价替代；采样率实验因设计不同不能与旧代理实验直接比较。

## 1. 一句话结论

**不是所有数据都变了。**

需要区分四类内容：

1. **25 组参数网格的原始验证结果没有变。** 旧服务器重跑版与新 Stage-1 的 200 条场景—模型记录逐项一致，仅运行时间重新计时。
2. **最终工作点发生替换。** 旧稿运行工作点为 `0.30/0.90`，最终稿使用验证集选出的 `0.25/0.985`；因此固定测试集上的 ADPV 主结果必须全部采用新结果。
3. **固定测试集、场景和植株没有变。** 新旧主结果均对应同一 6 个测试场景和同一 102 株植株参考注册表。
4. **采样率实验确实变了。** 旧实验是 21 个粘连簇、100%/10% 两档的 50 组代理网格；新实验是 7 个粘连簇、100%/50%/10%/5% 四档，并先冻结 `0.25/0.985` 再统一评价。

## 2. 版本定义

为避免把“旧数据”混成一类，本文件按以下名称区分。

| 名称 | 参数或设计 | 数据范围 | 本文档中的处理 |
|---|---|---|---|
| 旧稿运行配置 | `0.30/0.90` | 旧主结果、旧图表 | 仅作历史对照，不再作为论文最终结果 |
| 旧 25 组服务器重跑 | 25 组参数对 | 4 个验证场景 × 2 个模型 = 200 条记录 | 与最终 Stage-1 原始结果一致，可用于核查 |
| 旧聚合表 | 25 组参数对 | 由旧流程汇总 | 存在少量旧汇总误差，不再作为权威汇总 |
| 最终 Stage-1 | 25 组参数对，100% 原生密度 | 同一 4 个验证场景 × 2 个模型 | 最终选参证据，选中 `0.25/0.985` |
| 旧采样率代理实验 | 21 个粘连簇，100%/10% | 2 × 5 × 5 = 50 个代理配置 | 与最终实验设计不同，不能混用 |
| 最终 Stage-2 | 7 个粘连簇，100%/50%/10%/5% | 冻结 `0.25/0.985`，每簇每档 15 次试验 | 最终采样率稳健性证据 |

## 3. 哪些没有变

### 3.1 数据划分与评价对象没有变

- 验证场景仍为：`cloudR3`、`cloudR6`、`cloudR16`、`cloudR20`。
- 测试场景仍为：`cloudR2`、`cloudR5`、`cloudR9`、`cloudR12`、`cloudR14`、`cloudR18`。
- 固定测试集仍为 6 个场景、102 株植株。
- 训练、验证、测试划分没有因为超参数实验而改变。
- 测试场景没有参与参数选择。

### 3.2 25 组验证选参设计没有变

| 项目 | 内容 |
|---|---|
| 参数网格 | `min_peak_dist_m ∈ {0.20, 0.25, 0.30, 0.35, 0.40} m` |
| 参数网格 | `valley_depth_rel ∈ {0.980, 0.985, 0.990, 0.995, 1.000}` |
| 模型 | PointNeXt-L、PointGroup |
| 验证场景 | 4 个 |
| 原始记录 | 25 × 2 × 4 = 200 条场景—模型记录 |
| 主指标 | 8 条验证记录的 pooled mean instance F1 |
| 选中参数 | `0.25/0.985` |

### 3.3 25 组原始结果没有变

按 `(model, scene_id, min_peak_dist_m, valley_depth_rel)` 对齐旧服务器重跑版和最终 Stage-1：

| 指标 | 旧服务器重跑 | 最终 Stage-1 | 最大绝对差异 |
|---|---:|---:|---:|
| Instance precision | 200 条 | 200 条 | `0` |
| Instance recall | 200 条 | 200 条 | `0` |
| Instance F1 | 200 条 | 200 条 | `0` |
| Instance mIoU | 200 条 | 200 条 | `0` |
| Semantic mIoU | 200 条 | 200 条 | `0` |
| Count MAE | 200 条 | 200 条 | `0` |
| Coverage | 200 条 | 200 条 | `0` |

旧服务器汇总表与新 `stage1_100pct_25pairs.csv` 的全部核心指标也一致。唯一系统性变化是 `runtime_s` 重新计时：

- 200 条记录中，运行时间最大绝对变化约 `0.724 s`；
- 25 组汇总的平均运行时间最大变化约 `0.191 s`。

运行时间变化不影响参数排序和选中结果。

### 3.4 选中参数和排名没有变

最终选中参数仍为：

```text
min_peak_dist_m = 0.25
valley_depth_rel = 0.985
```

该参数对的 8 条验证记录池化结果为：

| 指标 | 数值 |
|---|---:|
| Instance precision | 0.8481 |
| Instance recall | 0.7795 |
| Instance F1 | **0.8105** |
| Instance mIoU | 0.7063 |
| Semantic mIoU | 0.7082 |
| Count MAE | 1.6250 |
| Coverage | 77.95% |

池化 F1 全部 25 组结果（按选参排名排序）：

| 排名 | min_peak_dist_m | valley_depth_rel | P | R | F1 | Instance mIoU | Semantic mIoU | Count MAE | Coverage |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0.25 | 0.985 | 0.8481 | 0.7795 | **0.8105** | 0.7063 | 0.7082 | 1.6250 | 0.7795 |
| 2 | 0.25 | 0.990 | 0.8377 | 0.7711 | 0.8013 | 0.7108 | 0.7082 | 1.6250 | 0.7711 |
| 3 | 0.25 | 1.000 | 0.8377 | 0.7711 | 0.8013 | 0.7105 | 0.7082 | 1.6250 | 0.7711 |
| 4 | 0.25 | 0.980 | 0.8377 | 0.7711 | 0.8013 | 0.7015 | 0.7082 | 1.6250 | 0.7711 |
| 5 | 0.25 | 0.995 | 0.8294 | 0.7580 | 0.7902 | 0.7100 | 0.7082 | 1.7500 | 0.7580 |
| 6 | 0.30 | 0.980 | 0.8234 | 0.7532 | 0.7850 | 0.7014 | 0.7082 | 1.7500 | 0.7532 |
| 7 | 0.30 | 0.995 | 0.8234 | 0.7532 | 0.7850 | 0.7002 | 0.7082 | 1.7500 | 0.7532 |
| 8 | 0.30 | 1.000 | 0.8234 | 0.7532 | 0.7850 | 0.7002 | 0.7082 | 1.7500 | 0.7532 |
| 9 | 0.30 | 0.985 | 0.8234 | 0.7532 | 0.7850 | 0.7000 | 0.7082 | 1.7500 | 0.7532 |
| 10 | 0.30 | 0.990 | 0.8234 | 0.7532 | 0.7850 | 0.7000 | 0.7082 | 1.7500 | 0.7532 |
| 11 | 0.20 | 0.990 | 0.8013 | 0.7681 | 0.7832 | 0.6913 | 0.7082 | 0.8750 | 0.7681 |
| 12 | 0.35 | 0.980 | 0.8328 | 0.7418 | 0.7821 | 0.7050 | 0.7082 | 2.1250 | 0.7418 |
| 13 | 0.35 | 0.985 | 0.8328 | 0.7418 | 0.7821 | 0.7037 | 0.7082 | 2.1250 | 0.7418 |
| 14 | 0.35 | 0.990 | 0.8328 | 0.7418 | 0.7821 | 0.7037 | 0.7082 | 2.1250 | 0.7418 |
| 15 | 0.35 | 0.995 | 0.8328 | 0.7418 | 0.7821 | 0.7037 | 0.7082 | 2.1250 | 0.7418 |
| 16 | 0.35 | 1.000 | 0.8328 | 0.7418 | 0.7821 | 0.7037 | 0.7082 | 2.1250 | 0.7418 |
| 17 | 0.20 | 1.000 | 0.7845 | 0.7616 | 0.7711 | 0.6983 | 0.7082 | 1.1250 | 0.7616 |
| 18 | 0.20 | 0.995 | 0.7810 | 0.7532 | 0.7652 | 0.6902 | 0.7082 | 1.0000 | 0.7532 |
| 19 | 0.20 | 0.980 | 0.7895 | 0.7401 | 0.7620 | 0.6862 | 0.7082 | 1.2500 | 0.7401 |
| 20 | 0.20 | 0.985 | 0.7847 | 0.7317 | 0.7552 | 0.6902 | 0.7082 | 1.3750 | 0.7317 |
| 21 | 0.40 | 0.980 | 0.7652 | 0.6576 | 0.7044 | 0.7031 | 0.7082 | 2.7500 | 0.6576 |
| 22 | 0.40 | 0.985 | 0.7652 | 0.6576 | 0.7044 | 0.7031 | 0.7082 | 2.7500 | 0.6576 |
| 23 | 0.40 | 0.990 | 0.7652 | 0.6576 | 0.7044 | 0.7031 | 0.7082 | 2.7500 | 0.6576 |
| 24 | 0.40 | 0.995 | 0.7652 | 0.6576 | 0.7044 | 0.7031 | 0.7082 | 2.7500 | 0.6576 |
| 25 | 0.40 | 1.000 | 0.7652 | 0.6576 | 0.7044 | 0.7031 | 0.7082 | 2.7500 | 0.6576 |

每个参数对对应 8 条验证记录（2 个模型 × 4 个基准场景），25 组共 200 条场景—模型记录。
排名仅用于选参；F1 相同时按预先规定的 tie-breaker 顺序排序。
逐场景原始记录：`revision_data/final_v6_ransac/sequential_sampling_20261201/stage1_100pct_scene_metrics.csv`。

按 `min_peak_dist_m` 分组的最佳验证 F1：

| `min_peak_dist_m` | 该水平最佳 `valley_depth_rel` | 最佳池化 F1 |
|---:|---:|---:|
| 0.20 | 0.990 | 0.7832 |
| 0.25 | 0.985 | **0.8105** |
| 0.30 | 0.980 | 0.7850 |
| 0.35 | 0.980 | 0.7821 |
| 0.40 | 0.980 | 0.7044 |

### 3.5 Base 结果没有因为 ADPV 参数改变而变化

ADPV 只作用于后处理阶段，不改变语义分割 backbone 和 Base 实例结果。

在固定测试集结果中：

- Base 的 P、R、F1、MAE、Coverage 与旧版一致；
- Base 的 Instance mIoU 最大绝对变化约 `4.2e-5`，Semantic mIoU 最大绝对变化约 `1.2e-4`；
- 明显变化集中在 `refinement = adpv` 的配置。

## 4. 哪些变了

### 4.1 运行工作点由 `0.30/0.90` 改为 `0.25/0.985`

旧稿的工程运行配置为 `0.30/0.90`。最终稿不使用该配置作为主结果，而是使用验证集选出的 `0.25/0.985`。

这不是测试集重新选参，而是：

1. 在 4 个验证场景、100% 原始密度上完成 25 组选参；
2. 在写入测试评价前冻结 `0.25/0.985`；
3. 所有主结果、配对性状、消融、效率和采样率实验统一使用该参数。

### 4.2 固定测试集 ADPV 主结果发生变化

主结果聚合口径：

- 18 个主配置 = 9 个模型—聚类组合 × Base/ADPV；
- 其中 ADPV 主配置为 9 个；
- HDBSCAN 另有 4 个模型组合，单独作为失败模式修复结果报告。

9 个 ADPV 主配置的平均值：

| 指标 | 旧版 `0.30/0.90` | 最终版 `0.25/0.985` | 变化 |
|---|---:|---:|---:|
| Instance precision | 0.8741 | 0.8662 | -0.0079 |
| Instance recall | 0.8697 | 0.8749 | +0.0052 |
| Instance F1 | **0.8709** | **0.8691** | **-0.0018** |
| Instance mIoU | 0.7477 | 0.7433 | -0.0044 |
| Semantic mIoU | 0.7147 | 0.7147 | 约 `0` |
| Count MAE | 1.0000 | 1.1667 | +0.1667 |
| Coverage | 0.8290 | 0.8355 | +0.0065 |

按聚类方法统计 ADPV 平均 F1：

| 聚类方法 | 旧版 F1 | 最终版 F1 | 变化 |
|---|---:|---:|---:|
| MeanShift | 0.8725 | 0.8699 | -0.0025 |
| Native | 0.8648 | **0.8904** | **+0.0256** |
| Watershed-3D | 0.8709 | 0.8629 | -0.0080 |

主要结论：

- 主结果整体不是全面提升，而是**F1 小幅下降、Coverage 小幅上升、MAE 略增、Native 明显提升**；
- 最优组合仍为 RandLA-Net + MeanShift + ADPV：
  - 旧版 F1：0.9082
  - 最终版 F1：**0.9094**；
- 因此论文不能写“新参数使所有主结果均提升”，只能写“采用验证集冻结的统一工作点后，主结论和最优组合保持一致，但不同配置存在有增有减”。

HDBSCAN 单独统计：

| 指标 | 旧版 HDBSCAN ADPV | 最终版 HDBSCAN ADPV |
|---|---:|---:|
| 四模型平均 F1 | 0.8231 | 0.8181 |
| 四模型平均 Count MAE | 3.2917 | 2.7083 |

HDBSCAN 仍应表述为“对严重失败基线的修复”，不能表述为所有指标全面提升。

### 4.3 旧聚合表存在少量汇总差异

旧文件：

```text
revision_data/final_v6_ransac/joint_hyperparam_sensitivity_active_20261127/expanded_joint_all_metrics_ranked.csv
```

与新文件：

```text
revision_data/final_v6_ransac/sequential_sampling_20261201/stage1_100pct_25pairs.csv
```

并非完全逐位一致：

- 大部分参数的 Instance mIoU 差异约为 `1e-5` 量级；
- `0.20/0.980` 与 `0.20/0.985` 的 P/R/F1 差异约为 `0.008–0.010`；
- 例如 `0.20/0.980` 的 F1：
  - 旧聚合表：0.7527
  - 最终重新汇总：0.7620；
- 例如 `0.20/0.985` 的 F1：
  - 旧聚合表：0.7459
  - 最终重新汇总：0.7552。

这些差异来自旧聚合表的汇总口径或数值一致性问题，不是 200 条原始场景结果发生变化。权威顺序应为：

1. 先使用 200 条 `scene_metrics.csv` 原始记录；
2. 再使用最终 `stage1_100pct_25pairs.csv` 汇总；
3. 旧 `expanded_joint_all_metrics_ranked.csv` 仅作历史核查。

### 4.4 采样率实验设计发生变化

旧设计与最终设计不可直接比较：

| 项目 | 旧采样率代理实验 | 最终 Stage-2 |
|---|---|---|
| 粘连簇 | 21 个 | 7 个 |
| 采样率 | 100%、10% | 100%、50%、10%、5% |
| 参数设置 | 25 组参数 × 2 个采样率 | 先冻结 `0.25/0.985`，再评价采样率 |
| 是否重新选参 | 参数网格覆盖采样率 | 不重新选参 |
| 实验目的 | 参数密度响应代理分析 | 冻结参数的采样率稳健性 |
| 记录规模 | 50 个汇总配置 | 每簇每档 15 次配对试验 |

同一个 `0.25/0.985` 在旧、新代理实验中的数值也不同：

| 采样率 | 旧 21 簇代理 MAE | 新 7 簇代理 MAE |
|---:|---:|---:|
| 100% | 0.6667 | 1.0000 |
| 50% | 未做 | 1.1905 |
| 10% | 1.0349 | 1.0095 |
| 5% | 未做 | 1.0762 |

差异主要来自：

1. 粘连簇集合从 21 个变为 7 个；
2. 采样率档位从 2 档变为 4 档；
3. 新实验采用嵌套抽样；
4. 新实验在参数冻结后统一评价。

因此，旧 100%/10% 代理表不能用于解释新的 50%/5% 结果。

### 4.5 完整流水线在低采样率下出现密度阈值失效

最终 Stage-2 的完整流水线结果：

| 采样率 | n | P | R | F1 | Instance mIoU | Semantic mIoU | Count MAE | Coverage |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 100% | 8 | 0.8481 | 0.7795 | 0.8105 | 0.7063 | 0.7082 | 1.6250 | 0.7795 |
| 50% | 40 | 0.7616 | 0.5462 | 0.6281 | 0.6962 | 0.7544 | 5.2750 | 0.5462 |
| 10% | 40 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.6088 | 15.0000 | 0.0000 |
| 5% | 40 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.4766 | 15.0000 | 0.0000 |

**100% 与 50% 模型级结果**

| 采样率 | 模型 | n | P | R | F1 | Instance mIoU | Semantic mIoU | Count MAE | Coverage |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 100% | PointNeXt-L | 4 | 0.8395 | 0.7211 | 0.7751 | 0.6949 | 0.6905 | 2.2500 | 0.7211 |
| 100% | PointGroup | 4 | 0.8567 | 0.8378 | 0.8459 | 0.7177 | 0.7258 | 1.0000 | 0.8378 |
| 50% | PointNeXt-L | 20 | 0.8183 | 0.5755 | 0.6675 | 0.6931 | 0.8015 | 5.3500 | 0.5755 |
| 50% | PointGroup | 20 | 0.7049 | 0.5170 | 0.5887 | 0.6994 | 0.7072 | 5.2000 | 0.5170 |

**100% 与 50% 全部场景—试验记录**

| 采样率 | 模型 | 场景 | 试验 | P | R | F1 | Instance mIoU | Semantic mIoU | Count MAE | Coverage |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 100% | PointNeXt-L | cloudR3 | 0 | 0.6667 | 0.5333 | 0.5926 | 0.7059 | 0.5851 | 3.0000 | 0.5333 |
| 100% | PointNeXt-L | cloudR6 | 0 | 1.0000 | 0.9091 | 0.9524 | 0.7148 | 0.6783 | 1.0000 | 0.9091 |
| 100% | PointNeXt-L | cloudR16 | 0 | 0.7500 | 0.6000 | 0.6667 | 0.6502 | 0.7072 | 3.0000 | 0.6000 |
| 100% | PointNeXt-L | cloudR20 | 0 | 0.9412 | 0.8421 | 0.8889 | 0.7087 | 0.7915 | 2.0000 | 0.8421 |
| 100% | PointGroup | cloudR3 | 0 | 0.8667 | 0.8667 | 0.8667 | 0.7233 | 0.6947 | 0.0000 | 0.8667 |
| 100% | PointGroup | cloudR6 | 0 | 0.8333 | 0.9091 | 0.8696 | 0.7730 | 0.7659 | 1.0000 | 0.9091 |
| 100% | PointGroup | cloudR16 | 0 | 0.7857 | 0.7333 | 0.7586 | 0.6538 | 0.6488 | 1.0000 | 0.7333 |
| 100% | PointGroup | cloudR20 | 0 | 0.9412 | 0.8421 | 0.8889 | 0.7205 | 0.7939 | 2.0000 | 0.8421 |
| 50% | PointNeXt-L | cloudR3 | 0 | 0.9167 | 0.7333 | 0.8148 | 0.7509 | 0.7693 | 3.0000 | 0.7333 |
| 50% | PointNeXt-L | cloudR3 | 1 | 0.9231 | 0.8000 | 0.8571 | 0.7305 | 0.7693 | 2.0000 | 0.8000 |
| 50% | PointNeXt-L | cloudR3 | 2 | 1.0000 | 0.8000 | 0.8889 | 0.7310 | 0.7697 | 3.0000 | 0.8000 |
| 50% | PointNeXt-L | cloudR3 | 3 | 0.9091 | 0.6667 | 0.7692 | 0.7239 | 0.7754 | 4.0000 | 0.6667 |
| 50% | PointNeXt-L | cloudR3 | 4 | 0.9167 | 0.7333 | 0.8148 | 0.7202 | 0.7651 | 3.0000 | 0.7333 |
| 50% | PointNeXt-L | cloudR6 | 0 | 0.8750 | 0.6364 | 0.7368 | 0.6766 | 0.7531 | 3.0000 | 0.6364 |
| 50% | PointNeXt-L | cloudR6 | 1 | 1.0000 | 0.9091 | 0.9524 | 0.7231 | 0.7474 | 1.0000 | 0.9091 |
| 50% | PointNeXt-L | cloudR6 | 2 | 0.8889 | 0.7273 | 0.8000 | 0.6563 | 0.7581 | 2.0000 | 0.7273 |
| 50% | PointNeXt-L | cloudR6 | 3 | 1.0000 | 0.8182 | 0.9000 | 0.6884 | 0.7584 | 2.0000 | 0.8182 |
| 50% | PointNeXt-L | cloudR6 | 4 | 0.8750 | 0.6364 | 0.7368 | 0.7311 | 0.7458 | 3.0000 | 0.6364 |
| 50% | PointNeXt-L | cloudR16 | 0 | 0.9091 | 0.6667 | 0.7692 | 0.6993 | 0.8612 | 4.0000 | 0.6667 |
| 50% | PointNeXt-L | cloudR16 | 1 | 0.8889 | 0.5333 | 0.6667 | 0.6317 | 0.8576 | 6.0000 | 0.5333 |
| 50% | PointNeXt-L | cloudR16 | 2 | 0.8000 | 0.5333 | 0.6400 | 0.7052 | 0.8588 | 5.0000 | 0.5333 |
| 50% | PointNeXt-L | cloudR16 | 3 | 0.9091 | 0.6667 | 0.7692 | 0.6610 | 0.8576 | 4.0000 | 0.6667 |
| 50% | PointNeXt-L | cloudR16 | 4 | 0.6250 | 0.3333 | 0.4348 | 0.7128 | 0.8533 | 7.0000 | 0.3333 |
| 50% | PointNeXt-L | cloudR20 | 0 | 0.3333 | 0.1053 | 0.1600 | 0.6914 | 0.8253 | 13.0000 | 0.1053 |
| 50% | PointNeXt-L | cloudR20 | 1 | 0.7778 | 0.3684 | 0.5000 | 0.6725 | 0.8235 | 10.0000 | 0.3684 |
| 50% | PointNeXt-L | cloudR20 | 2 | 0.5714 | 0.2105 | 0.3077 | 0.5935 | 0.8252 | 12.0000 | 0.2105 |
| 50% | PointNeXt-L | cloudR20 | 3 | 0.4286 | 0.1579 | 0.2308 | 0.7078 | 0.8281 | 12.0000 | 0.1579 |
| 50% | PointNeXt-L | cloudR20 | 4 | 0.8182 | 0.4737 | 0.6000 | 0.6546 | 0.8282 | 8.0000 | 0.4737 |
| 50% | PointGroup | cloudR3 | 0 | 0.9231 | 0.8000 | 0.8571 | 0.7474 | 0.6911 | 2.0000 | 0.8000 |
| 50% | PointGroup | cloudR3 | 1 | 0.8333 | 0.6667 | 0.7407 | 0.7367 | 0.6890 | 3.0000 | 0.6667 |
| 50% | PointGroup | cloudR3 | 2 | 0.8333 | 0.6667 | 0.7407 | 0.7317 | 0.6917 | 3.0000 | 0.6667 |
| 50% | PointGroup | cloudR3 | 3 | 0.9286 | 0.8667 | 0.8966 | 0.7316 | 0.6938 | 1.0000 | 0.8667 |
| 50% | PointGroup | cloudR3 | 4 | 0.9091 | 0.6667 | 0.7692 | 0.7350 | 0.6982 | 4.0000 | 0.6667 |
| 50% | PointGroup | cloudR6 | 0 | 0.6667 | 0.5455 | 0.6000 | 0.7300 | 0.6862 | 2.0000 | 0.5455 |
| 50% | PointGroup | cloudR6 | 1 | 0.8889 | 0.7273 | 0.8000 | 0.6867 | 0.6846 | 2.0000 | 0.7273 |
| 50% | PointGroup | cloudR6 | 2 | 0.8889 | 0.7273 | 0.8000 | 0.7233 | 0.7015 | 2.0000 | 0.7273 |
| 50% | PointGroup | cloudR6 | 3 | 0.7143 | 0.4545 | 0.5556 | 0.6345 | 0.7009 | 4.0000 | 0.4545 |
| 50% | PointGroup | cloudR6 | 4 | 1.0000 | 0.9091 | 0.9524 | 0.6883 | 0.6854 | 1.0000 | 0.9091 |
| 50% | PointGroup | cloudR16 | 0 | 0.3333 | 0.2000 | 0.2500 | 0.6701 | 0.6545 | 6.0000 | 0.2000 |
| 50% | PointGroup | cloudR16 | 1 | 0.8182 | 0.6000 | 0.6923 | 0.6665 | 0.6541 | 4.0000 | 0.6000 |
| 50% | PointGroup | cloudR16 | 2 | 0.7273 | 0.5333 | 0.6154 | 0.5973 | 0.6495 | 4.0000 | 0.5333 |
| 50% | PointGroup | cloudR16 | 3 | 0.7778 | 0.4667 | 0.5833 | 0.6138 | 0.6514 | 6.0000 | 0.4667 |
| 50% | PointGroup | cloudR16 | 4 | 0.8333 | 0.6667 | 0.7407 | 0.6977 | 0.6583 | 3.0000 | 0.6667 |
| 50% | PointGroup | cloudR20 | 0 | 0.2857 | 0.1053 | 0.1538 | 0.8767 | 0.7908 | 12.0000 | 0.1053 |
| 50% | PointGroup | cloudR20 | 1 | 0.3750 | 0.1579 | 0.2222 | 0.6666 | 0.7912 | 11.0000 | 0.1579 |
| 50% | PointGroup | cloudR20 | 2 | 0.3333 | 0.1053 | 0.1600 | 0.7385 | 0.7872 | 13.0000 | 0.1053 |
| 50% | PointGroup | cloudR20 | 3 | 0.6000 | 0.3158 | 0.4138 | 0.6992 | 0.7911 | 9.0000 | 0.3158 |
| 50% | PointGroup | cloudR20 | 4 | 0.4286 | 0.1579 | 0.2308 | 0.6154 | 0.7935 | 12.0000 | 0.1579 |

100% 共 8 条记录（2 个模型 × 4 个场景）；50% 共 40 条记录（2 个模型 × 4 个场景 × 5 次配对试验）。
100% 为原生点云参考评价，对应试验编号 0；50% 对应试验编号 0–4。
原始记录：`revision_data/final_v6_ransac/sequential_sampling_20261201/stage2_end2end_all_rates_scene_metrics.csv`。


10%/5% 的实例指标为零，原因是完整流水线仍使用：

- `min_cluster_points = 2000`；
- 绝对密度过滤；
- 碎片过滤等固定阈值。

语义分割仍有非零 mIoU，但实例全部被过滤。因此：

- 不能把 10%/5% 的零实例结果归因于两个 ADPV 参数失效；
- 不能把它写成模型低密度泛化能力；
- 只能写成“固定绝对密度阈值下的完整流水线限制”。

## 5. 论文应该怎么写

### 5.1 总原则

论文只报告一套最终协议，不在正文中叙述“旧参数/新参数”的内部修订过程。

推荐结构：

- **Methods：**说明验证集选参、网格、主准则、冻结顺序和测试集隔离；
- **Results 主文：**只报告 `0.25/0.985` 下的固定测试集结果；
- **补充材料：**给出 25 组选参表或热图；
- **Response / Cover letter：**说明工作点已由验证集选择并冻结，所有最终评价已统一重跑；
- **Discussion：**明确 `0.25/0.985` 不是每个模型、每个指标或测试集上的全局最优。

### 5.2 Methods 可直接使用的英文表述

> ADPV contains two user-defined parameters: the minimum peak distance and the relative valley-depth threshold. We selected one operating point exclusively on the four validation scenes at the native point density and excluded all six test scenes from parameter selection. A prespecified 5 x 5 grid over `min_peak_dist_m` and `valley_depth_rel` was evaluated end-to-end with PointNeXt-L and PointGroup. The primary criterion was the pooled mean instance F1 over the eight validation scene-model records. The selected pair, `0.25 m / 0.985`, was written to a freeze manifest before the fixed test cohort was evaluated and was held unchanged for all subsequent main, paired-trait, ablation, efficiency, and sampling-rate analyses. The test split, scene-to-plant mapping, and 102-plant reference registry remained unchanged.

### 5.3 Results 可直接使用的英文表述

> Across the 25 validation-only parameter pairs, the frozen operating point `0.25 m / 0.985` achieved a pooled instance F1 of 0.8105. All reported fixed-cohort results were then obtained with this single operating point. The best fixed-cohort ADPV result was 0.9094 F1 for RandLA-Net with MeanShift. Because model-specific validation optima differed, this operating point is interpreted as the prespecified pooled validation choice rather than a per-model or per-metric optimum.

### 5.4 Discussion / Limitation 可直接使用的英文表述

> The selected operating point does not improve every model, metric, or scene uniformly. MeanShift and Watershed-3D showed small average F1 decreases relative to the legacy operating point, whereas Native improved, and the best configuration remained RandLA-Net with MeanShift. In addition, the full pipeline contains an absolute minimum-cluster-size threshold of 2,000 points; consequently, the 10% and 5% sampling-rate evaluations produced no retained instances even though semantic segmentation remained non-degenerate. This result characterizes the fixed-density pipeline limit and is not attributed to the two ADPV parameters alone.

### 5.5 补充材料建议

推荐放入补充材料：

| 内容 | 推荐位置 | 说明 |
|---|---|---|
| 25 组参数选择完整表 | Supplementary Table | 列：参数对、P、R、F1、Instance mIoU、Count MAE、Coverage、排名 |
| 25 组 F1 热图 | Supplementary Figure | 使用 `stage1_100pct_selection_heatmap.pdf` |
| 采样率代理曲线 | 可选 Supplementary Figure | 必须注明仅为 ADPV split-only proxy，不代表完整流水线性能 |
| 完整采样率表 | 可选 Supplementary Table | 同时报告 10%/5% 受固定密度阈值影响 |

主文不建议放采样率曲线。若编辑没有要求密度稳健性，只在 Methods 或 Discussion 中用一段说明即可。

### 5.6 Cover letter / Response 可直接使用的表述

> We did not change the training/validation/test split. The ADPV operating point was selected only on the four validation scenes using a prespecified 5 x 5 grid and a pooled validation instance-F1 criterion, then frozen before any final test evaluation. All fixed-cohort segmentation results, paired-trait comparisons, ablation, efficiency measurements, and sampling-rate analyses were rerun with the same frozen point, `0.25 m / 0.985`. The six test scenes and the 102-plant reference registry are unchanged.

如果编辑追问“为什么主结果与上一版不同”，建议如实回答：

> The previous operational setting (`0.30/0.90`) was replaced by the validation-selected and frozen setting (`0.25/0.985`). The test cohort was unchanged; only the ADPV post-processing working point was changed. The resulting differences are mixed rather than uniformly favorable, and the paper reports the final frozen results without selecting a model-specific parameter on the test set.

### 5.7 不应写入论文的表述

不要写：

- “`0.25/0.985` 是每个模型、每个指标和每个场景的全局最优”；
- “新参数使所有主结果全面提升”；
- “旧参数和新参数是在两个独立队列上比较”；
- “测试集结果用于确认参数选择”；
- “10%/5% 采样率下 ADPV 参数失效”；
- “代理采样率结果等于完整流水线分割性能”；
- “旧 21 簇双采样率实验可以解释新的 50%/5% 结果”。

可以写：

- “`0.25/0.985` 是预设验证准则下的单个统一工作点”；
- “测试场景未参与参数选择”；
- “最终主结果、性状、消融、效率和采样率实验使用同一冻结参数”；
- “参数选择带来有增有减的配置级变化，最优方法结论保持稳定”；
- “低采样率的实例零结果由固定绝对密度阈值导致”。

## 6. 论文中需要同步的图表与表格

| 项目 | 应使用的最终数据 |
|---|---|
| Table 2 主结果 | `main_unified_final_025_0985_20261129/main_results_for_report.csv` |
| 场景级主结果 | `main_unified_final_025_0985_20261129/scene_method_metrics.csv` |
| 场景—植株—方法—指标映射 | `main_unified_final_025_0985_20261129/scene_plant_method_metrics.csv` |
| 25 组选参汇总 | `sequential_sampling_20261201/stage1_100pct_25pairs.csv` |
| 25 组原始记录 | `sequential_sampling_20261201/stage1_100pct_scene_metrics.csv` |
| 选参热图 | `sequential_sampling_20261201/stage1_100pct_selection_heatmap.pdf` |
| 采样率代理结果 | `sequential_sampling_20261201/stage2_proxy_by_rate.csv` |
| 采样率完整流水线结果 | `sequential_sampling_20261201/stage2_end2end_by_rate_pooled.csv` |

## 7. 权威文件与 SHA256

| 文件 | SHA256 |
|---|---|
| `stage1_100pct_25pairs.csv` | `22e418aea3c58b42229bc278c50db02f90de043bd527aed45bdf039f40766542` |
| `stage1_100pct_scene_metrics.csv` | `e1b90f3816299ef4ca9946fbfd80fbf7d0c696dd137026d85da9193bdec3c460` |
| `selected_parameters.json` | `76bb1ece851cee0312debc579462f9ff09bfce623c2ffad8e5f641cd3c86c7be` |
| `stage2_proxy_by_rate.csv` | `005210639c233cbeb9188dee8def91f279f88059fdc56f04fffc260bc94b2bb8` |
| `stage2_end2end_by_rate_pooled.csv` | `a695d5d268e29bdddbbfed1db3a36e5f2db8a733d115afda9ac9c79cf683d8f2` |
| 最终 `main_results_for_report.csv` | `57b0c26dcaa5d99bc55af4aa2f04c7f4e6d861a28524414f1c0773f5472575de` |
| 旧 `main_results_for_report.csv` | `bc3fed366f57b778a08dbbfd7d4c336681fdbe9822893ef859819cc149b4027e` |

## 8. 最终检查清单

- [ ] 全文只使用 `0.25/0.985` 的最终主结果，不再引用 `0.30/0.90` 的主结果数值。
- [ ] Table 2、主图、逐场景表和逐植株表均来自 `main_unified_final_025_0985_20261129`。
- [ ] Methods 明确写明 4 个验证场景、25 组网格、主指标、冻结顺序和 6 个测试场景排除。
- [ ] 不宣称 `0.25/0.985` 是逐模型或逐指标最优。
- [ ] 不把新旧采样率实验混为同一设计。
- [ ] 10%/5% 的零实例结果只归因于固定绝对密度阈值。
- [ ] Cover letter 写明前稿编号 `COMPAG-D-26-10878`。
- [ ] 若编辑询问版本差异，明确说明测试队列未变，变化来自冻结的 ADPV 工作点替换和统一重跑。
