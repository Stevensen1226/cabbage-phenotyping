# COMPAG-D-26-10878：Table 5 组件消融数据核查

> 核查日期：2026-12-04  
> 核查对象：论文 p26 Table 5 “Ablation results of the DPVIS and kNN-R components”  
> 数据来源：`revision_data/final_v6_ransac/ablation_final_025_0985_20261129/ablation_summary.csv`  
> 配置来源：`revision_data/final_v6_ransac/configs/ransac_retrain_20261111/ablation_v2/`

## 1. 核查结论

**Table 5 的数值本身与当前消融实验输出一致，但配置标签不一致。**

当前 Table 5 的 PointGroup 行不是纯 NMS，而是：

```text
PointGroup + NMS proposals + Watershed-3D hybrid
```

证据如下：

- 消融配置 `pointgroup_base.yaml`、`pointgroup_split_only.yaml`、`pointgroup_full.yaml` 均为：
  - `segmentation.method: hybrid`
  - `proposal_selection: nms`
  - `instance.method: watershed_3d`
- Table 5 的 PointGroup 数值与 `ablation_summary.csv` 完全一致。
- Table 5 的 PointGroup Base / Split+merge 数值同时与主结果表 Table 2 的 **PointGroup Watershed-3D** 行完全一致，而不是 NMS 行。

因此，当前应修改的是 **表头/表名和正文配置名称**，不是数值本身。

## 2. PointNeXt-L + Watershed-3D 数据核查

| 状态 | 论文 Table 5 | 消融 CSV | 是否一致 |
|---|---:|---:|---|
| Base P | 0.5398 | 0.5397817 | 是 |
| Base R | 0.3921 | 0.3920687 | 是 |
| Base F1 | 0.4527 | 0.4527100 | 是 |
| Base mIoU | 0.6548 | 0.6548083 | 是 |
| Base MAE | 5.50 | 5.5000 | 是 |
| Split-only P | 0.6985 | 0.6985009 | 是 |
| Split-only R | 0.7367 | 0.7366959 | 是 |
| Split-only F1 | 0.7154 | 0.7154127 | 是 |
| Split-only mIoU | 0.7081 | 0.7080876 | 是 |
| Split-only MAE | 1.67 | 1.6667 | 是 |
| Split+merge P | 0.7725 | 0.7725309 | 是 |
| Split+merge R | 0.7785 | 0.7785453 | 是 |
| Split+merge F1 | 0.7746 | 0.7746365 | 是 |
| Split+merge mIoU | 0.7156 | 0.7155961 | 是 |
| Split+merge MAE | 1.00 | 1.0000 | 是 |

## 3. PointGroup 行数据核查

| 状态 | 论文 Table 5 | 消融 CSV | 是否一致 |
|---|---:|---:|---|
| Base P | 0.4941 | 0.4940885 | 是 |
| Base R | 0.3474 | 0.3474172 | 是 |
| Base F1 | 0.4045 | 0.4045044 | 是 |
| Base mIoU | 0.7280 | 0.7279566 | 是 |
| Base MAE | 5.83 | 5.8333 | 是 |
| Split-only P | 0.7594 | 0.7594343 | 是 |
| Split-only R | 0.8480 | 0.8479898 | 是 |
| Split-only F1 | 0.7986 | 0.7986245 | 是 |
| Split-only mIoU | 0.7364 | 0.7363646 | 是 |
| Split-only MAE | 2.50 | 2.5000 | 是 |
| Split+merge P | 0.8876 | 0.8875547 | 是 |
| Split+merge R | 0.9137 | 0.9137061 | 是 |
| Split+merge F1 | 0.8989 | 0.8988738 | 是 |
| Split+merge mIoU | 0.7410 | 0.7409716 | 是 |
| Split+merge MAE | 1.33 | 1.3333 | 是 |

## 4. 与主结果 Table 2 的交叉核对

| PointGroup 配置 | P | R | F1 | mIoU | MAE |
|---|---:|---:|---:|---:|---:|
| Table 2 NMS Base | 0.5935 | 0.4154 | 0.4859 | 0.7570 | 5.67 |
| Table 2 Watershed-3D Base | 0.4941 | 0.3474 | 0.4045 | 0.7280 | 5.83 |
| Table 5 “PointGroup (NMS)” Base | 0.4941 | 0.3474 | 0.4045 | 0.7280 | 5.83 |
| Table 2 NMS ADPV | 0.8605 | 0.9273 | 0.8904 | 0.7597 | 2.17 |
| Table 2 Watershed-3D ADPV | 0.8876 | 0.9137 | 0.8989 | 0.7410 | 1.33 |
| Table 5 “PointGroup (NMS)” Split+merge | 0.8876 | 0.9137 | 0.8989 | 0.7410 | 1.33 |

结论：

- Table 5 的 Base 和 Split+merge 行分别对应 Table 2 的 **Watershed-3D Base / ADPV**。
- Table 5 不对应 NMS Base / ADPV。
- 因而 Table 5 当前的真实配置是 **PointGroup hybrid + Watershed-3D**。

## 5. 增益计算核查

### PointNeXt-L + Watershed-3D

- DPVIS：`0.7154127 - 0.4527100 = +0.2627027`
- kNN-R：`0.7746365 - 0.7154127 = +0.0592238`
- Total：`0.7746365 - 0.4527100 = +0.3219265`

与论文 p27 的 `0.2627`、`0.0592`、`0.3219` 一致。

### PointGroup hybrid + Watershed-3D

- DPVIS：`0.7986245 - 0.4045044 = +0.3941201`
- kNN-R：`0.8988738 - 0.7986245 = +0.1002493`
- Total：`0.8988738 - 0.4045044 = +0.4943694`

与论文 p27 的 `0.3941`、`0.1003`、`0.4944` 一致。

## 6. 需要怎么改

### 当前数据不变时的推荐改法

将：

```text
PointGroup (NMS)
```

改为：

```text
PointGroup hybrid + Watershed-3D
```

同时把相关正文中的：

```text
PointGroup (NMS) baseline
```

改为：

```text
PointGroup hybrid + Watershed-3D baseline
```

这样 Table 5、Table 2 Watershed-3D 行和实际配置三者一致。

### 如果论文要保留“纯 NMS 组件消融”

不能用当前 Table 5 数值。必须：

1. 新建/使用 `segmentation.method: pointgroup` 的 native NMS 配置；
2. 分别运行 Base、Split only、Split+merge 三种状态；
3. 用新结果替换 Table 5 的 PointGroup 三行；
4. 表头保留 `PointGroup native NMS`。

目前已有主结果中的 native NMS ADPV 汇总值 `F1=0.8904`，但没有可直接用于 Table 5 的 native NMS Base/Split-only 三态消融数据，因此不能仅用该行补表。

## 7. 最终判断

- **数据数值：通过。** Table 5 与 `ablation_summary.csv` 一致，增益计算也正确。
- **配置标签：不通过。** Table 5 的 PointGroup 行实际是 Watershed hybrid，不是纯 NMS。
- **正文一致性：不通过。** p24、p26、p27 把该消融基线写成 `PointGroup (NMS)`，需要统一改为 `PointGroup hybrid + Watershed-3D`，或者重新跑 native NMS 消融。
