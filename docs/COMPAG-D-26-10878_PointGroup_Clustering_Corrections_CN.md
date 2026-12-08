# COMPAG-D-26-10878：PointGroup 聚类表述修改清单

> 依据文件：`C:/Users/steve/Documents/xwechat_files/wxid_83ej38p1baxo22_031e/msg/file/2026-12/main.pdf`  
> 标注版论文：`E:/Cabbage/docs/marked/COMPAG-D-26-10878_main_PointGroup_NMS_marked.pdf`  
> 固定实验配置：`0.25/0.985`；测试集：6 个场景、102 株参考植株。

## 1. 结论

论文中的 PointGroup 实际上有两条不同路径：

1. **Native NMS 路径**：PointGroup 语义预测后直接生成并筛选 proposal，不再使用 Watershed-3D、MeanShift 或 HDBSCAN。这条路径可以称为 **PointGroup native NMS / 无外部聚类**。
2. **Hybrid + clustering 路径**：保留 PointGroup 的 NMS proposals，并对未分配点使用 Watershed-3D、MeanShift 或 HDBSCAN。这条路径不能简单写成“PointGroup 语义输出 + 聚类”，更准确的说法是 **PointGroup hybrid + clusterer**。

因此，论文中需要修改的不是所有 `PointGroup`，而是以下两类表述：

- 把真正的 NMS 路径统一写成 `PointGroup native NMS` 或 `NMS (native)`。
- 把 PointGroup 的 Watershed-3D/MeanShift/HDBSCAN 行统一写成 `PointGroup hybrid + ...`，并说明 native proposals 仍然保留。

## 2. 必须优先修改的两处问题

### P0-1. Table 5 的 PointGroup 行标签与数值不一致

**位置：PDF p26，Table 5。**

当前表中写作：

```text
PointGroup (NMS)
0.4941 / 0.3474 / 0.4045 / 0.7280 / 5.83
```

但 Table 2 中：

| 配置 | P | R | F1 | mIoU | MAE |
|---|---:|---:|---:|---:|---:|
| PointGroup native NMS | 0.5935 | 0.4154 | 0.4859 | 0.7570 | 5.67 |
| PointGroup Watershed-3D | 0.4941 | 0.3474 | 0.4045 | 0.7280 | 5.83 |

所以 Table 5 的数值对应的是 **PointGroup Watershed-3D hybrid**，不是 NMS。当前不能只改文字，必须选择以下一种处理：

**方案 A（推荐，和现有数值及最终消融数据一致）：把 Table 5 改为 Watershed hybrid。**

```text
PointGroup hybrid + Watershed-3D
```

同时把 p24 和 p26 的消融文字全部改为：

```text
PointGroup hybrid + Watershed-3D
```

**方案 B（如果论文坚持报告 NMS 消融）：必须用 PointGroup native NMS 重新跑消融，替换 Table 5 的三行数值，不能保留当前的 0.4941/0.3474/0.4045/0.7280/5.83。**

### P0-2. Efficiency 句子把 NMS 和 Watershed-3D 混在一起

**位置：PDF p29，§3.7，约 line 460–462。**

当前句子：

```text
... RandLA-Net, PointNet++ and PointNeXt-L, and PointGroup (NMS) with Watershed-3D clustering.
```

这句话逻辑上自相矛盾：PointGroup 不可能同时是“纯 NMS”和“Watershed-3D clustering”。当前最终 efficiency JSON 实际指向：

```text
pointgroup_watershed_base_v6.yaml
pointgroup_watershed_adpv_v6.yaml
```

因此当前数据对应的是 **PointGroup hybrid + Watershed-3D**，不是 pure native NMS。

**推荐替换文本（保留当前效率数据）：**

```text
We evaluate the inference latency, frames per second (FPS), and memory usage of ADPV-Framework on four baseline configurations under the same fixed test cohort: RandLA-Net, PointNet++ and PointNeXt-L with Watershed-3D clustering, and PointGroup with a hybrid configuration in which native NMS proposals are completed by Watershed-3D for unassigned points. Fig. 10(a) shows that ADPV-Framework adds 158.8–207.6 ms, accounting for 5.52%–12.46% of the whole pipeline.
```

如果作者希望效率图中 PointGroup 真的是 pure NMS，则必须用 `pointgroup_native_*` 配置重新测时，然后改写为：

```text
... and PointGroup with native NMS and no external clustering.
```

不能直接用当前的 `pointgroup_watershed_*` 计时结果去支持 pure NMS 的表述。

## 3. 逐页修改清单

| 优先级 | PDF 位置 | 当前内容 | 问题 | 建议改法 |
|---|---|---|---|---|
| P0 | p26 Table 5 | `PointGroup (NMS)` + `0.4941/0.3474/...` | 数值实际对应 Watershed-3D | 当前数据下改为 `PointGroup hybrid + Watershed-3D`；若坚持 NMS，重新跑消融 |
| P0 | p29 §3.7 | `PointGroup (NMS) with Watershed-3D clustering` | NMS 与 clustering 混写；与当前 efficiency 配置不一致 | 改为 hybrid NMS proposals + Watershed-3D completion；或重跑 native NMS 效率 |
| P1 | p17 §3.3.1 | `semantic output of PointGroup is also combined with the three clustering algorithms` | 当前 PointGroup clustering 配置实际保留 native proposals，只对未分配点聚类，不是纯 semantic output + clusterer | 改成“native proposals retained; clusterer applied to unassigned points” |
| P1 | p16 Table 2 | `NMS` | 标签不够明确，容易与 hybrid 混淆 | 改为 `NMS (native)`，并加表注 |
| P1 | p18 结果正文 | `PointGroup + NMS`、`NMS configurations` | 术语不统一 | 改为 `PointGroup native NMS`、`native NMS configuration` |
| P1 | p19 Table 3 / p20 Table 4 | `NMS` | 表格标签省略了 native 含义 | 改为 `NMS (native)`，表注说明不使用外部聚类 |
| P1 | p24 §3.5 | 消融基线写 `PointGroup (NMS)` | 后续 Table 5 数值实际是 Watershed-3D | 改为 `PointGroup hybrid + Watershed-3D`，或重跑 NMS 消融 |
| P1 | p26 §3.5.2 | 多处 `PointGroup (NMS) baseline`、`PointGroup (NMS)` | 与 Table 5 数据来源不一致 | 统一改为 `PointGroup hybrid + Watershed-3D`（当前数据口径） |
| P1 | p27 line 435 | `PointGroup (NMS)` | 消融段落，仍应对应 Watershed hybrid | 改为 `PointGroup hybrid + Watershed-3D` |
| 保留 | p27–28 Figure 9 / cross-crop | `PointGroup (NMS)` | 跨作物图确实使用 native NMS | 建议统一为 `PointGroup native NMS`，并加一句“no external clustering” |
| P2 | Figure 6 caption | `PointGroup Base / ADPV` | 未说明 PointGroup 行采用 Watershed hybrid | 增加 `PointGroup hybrid + Watershed-3D` |
| P2 | Figure 7 caption | `PointGroup` paired sample | 未说明性状配对使用的 PointGroup 配置 | 增加 `PointGroup hybrid + Watershed-3D` |
| P2 | Figure 10 caption / Table 6 | `PointGroup` | 未说明 efficiency 的 hybrid 配置 | 增加 `PointGroup hybrid + Watershed-3D` 或 native NMS 说明 |

## 4. §3.3.1 推荐整段替换

**原文（p17，约 lines 275–287）：**

```text
The two categories of baselines differ in how plant instances are obtained after point-wise semantic segmentation. The first category consists of the semantic segmentation models RandLA-Net, PointNeXt-L and PointNet++, whose predictions are assembled into instances by MeanShift, HDBSCAN or Watershed-3D clustering. The second category is the end-to-end instance segmentation model PointGroup, which filters out most background points by point-wise semantic segmentation and then generates instance proposals from the semantic result through NMS. For a fair comparison under an identical post-processing pipeline, the semantic output of PointGroup is also combined with the three clustering algorithms. The corresponding configurations are labeled by the clustering algorithm, and the instances obtained directly through NMS are denoted as the NMS setting.
```

**建议替换为：**

```text
The two categories of baselines differ in how plant instances are obtained after point-wise semantic segmentation. RandLA-Net, PointNeXt-L and PointNet++ produce semantic predictions that are assembled into instances by MeanShift, HDBSCAN or Watershed-3D. PointGroup is an end-to-end instance segmentation model: it predicts point-wise semantics and generates instance proposals through NMS. We therefore report two PointGroup tracks. The native-NMS track uses the selected proposals directly and applies no external clustering; it is denoted NMS (native). In the hybrid track, the native proposals are retained and MeanShift, HDBSCAN or Watershed-3D is applied to the unassigned points; these configurations are labelled by the corresponding clusterer. All configurations are subsequently passed to ADPV for refinement.
```

如果当前实验并不是这种 hybrid 口径，而是“PointGroup 语义输出后完全重新聚类”，则不能使用上面的文字，必须先重跑 `pointgroup_*` 配置并把结果分表报告。

## 5. Table 2 推荐表注

在 Table 2 下方增加：

```text
NMS (native) denotes PointGroup proposals selected directly by NMS without an external clusterer. Watershed-3D, MeanShift and HDBSCAN rows for PointGroup are hybrid configurations: native proposals are retained and the corresponding clusterer is applied to unassigned points.
```

如果表中的 PointGroup clustering 行不是 hybrid，而是纯 semantic + clusterer，则应改为：

```text
Watershed-3D, MeanShift and HDBSCAN rows for PointGroup apply the corresponding clusterer to the PointGroup semantic foreground, without using PointGroup proposals.
```

**两种说法只能选一种，必须和实际配置文件一致。**

## 6. Results 文字替换建议

### p18

将：

```text
PointGroup + NMS achieved the best recall (0.927).
...
with its Watershed-3D and NMS configurations improving from F1-scores of 0.405 and 0.486 to 0.899 and 0.890, respectively.
```

改为：

```text
PointGroup native NMS achieved the best recall (0.927).
...
with its hybrid Watershed-3D and native-NMS configurations improving from F1-scores of 0.405 and 0.486 to 0.899 and 0.890, respectively.
```

### p19 和 p20

表格中的 `NMS` 改为 `NMS (native)`；正文中的：

```text
The PointGroup (NMS) setting likewise improves across all six scenes.
The PointGroup NMS setting recovered 46 plants with zero loss.
```

改为：

```text
The PointGroup native-NMS setting likewise improved across all six scenes.
The PointGroup native-NMS setting recovered 46 plants with zero loss.
```

## 7. §3.5 消融与 Table 5 推荐改法

**当前数据口径下，推荐把消融基线改为 PointGroup hybrid + Watershed-3D。**

### p24 文字

将：

```text
... two baselines, PointNeXt-L + Watershed-3D and PointGroup (NMS).
```

改为：

```text
... two baselines, PointNeXt-L + Watershed-3D and PointGroup hybrid + Watershed-3D.
```

### Table 5 行名

将：

```text
PointGroup (NMS)
```

改为：

```text
PointGroup hybrid + Watershed-3D
```

### p26 和 p27 的消融文字

把 `PointGroup (NMS)` 统一替换为 `PointGroup hybrid + Watershed-3D`。尤其注意 p26 的：

```text
for the PointGroup (NMS) baseline
...
for PointGroup (NMS)
```

和 p27 的：

```text
for PointGroup (NMS)
```

## 8. 跨作物 Figure 9 保留 NMS

跨作物图确实使用 PointGroup native NMS，不能用 Watershed hybrid 的说法覆盖。建议把：

```text
PointGroup (NMS)
```

统一改为：

```text
PointGroup native NMS
```

并在 Figure 9 caption 中增加：

```text
Native NMS denotes PointGroup proposal selection without an external clusterer.
```

## 9. 对 `Revised_Manuscript_Text.md` 的对应修改

如果当前投稿正文使用 `docs/COMPAG-D-26-10878_Revised_Manuscript_Text.md`，还需要同步以下句子。

### Abstract

原句：

```text
Across four backbones and two clustering paradigms
```

建议：

```text
Across four backbones and multiple instance-assignment strategies (native NMS, Watershed-3D, MeanShift and HDBSCAN)
```

原句：

```text
PointGroup with Watershed-3D
```

建议：

```text
PointGroup with hybrid NMS + Watershed-3D
```

### §3.3 定量结果

原句：

```text
All Watershed-3D and MeanShift configurations were rerun through the same preprocessing, semantic-backbone, clustering, and KNN-R evaluation path.
```

建议：

```text
All reported Watershed-3D and MeanShift configurations were rerun through the same preprocessing, backbone, instance-assignment and KNN-R evaluation path; PointGroup clustering rows are hybrid configurations that retain native proposals and apply the named clusterer to unassigned points.
```

原句：

```text
PointGroup native improved in all six scenes.
```

建议：

```text
PointGroup native NMS improved in all six scenes.
```

### §3.5 消融

原句：

```text
PointGroup F1 changed from 0.4045 (Base) to 0.7986 (split only) and 0.8989 (split-plus-merge).
```

这里的数值是 Watershed hybrid 结果，建议改为：

```text
PointGroup hybrid + Watershed-3D F1 changed from 0.4045 (Base) to 0.7986 (split only) and 0.8989 (split-plus-merge).
```

### §3.7 Efficiency

在 p29 的替换句之外，Figure 10/Table 6 也应增加配置说明：

```text
PointGroup efficiency includes native NMS proposal generation and Watershed-3D completion for unassigned points.
```

## 10. 最终检查清单

- [ ] Table 2 的 `NMS (native)` 行确实对应 `0.5935/0.4154/0.4859/0.7570/5.67`。
- [ ] Table 5 的 PointGroup 行不再标成 NMS，或已经被真实 NMS 消融数据替换。
- [ ] §3.5 正文、Table 5、p27 消融段落三者配置名称完全一致。
- [ ] §3.7 efficiency 不再出现 `PointGroup (NMS) with Watershed-3D clustering`。
- [ ] Figure 6、Figure 7 的 PointGroup 行标明 hybrid + Watershed-3D。
- [ ] Figure 9 跨作物图保留 native NMS，并明确写 no external clustering。
- [ ] Table 2 表注和 §3.3.1 方法段采用同一套 hybrid 定义。
- [ ] 如果作者要声称“PointGroup 使用的是纯聚类”，必须确认 `segmentation.method` 不是 `hybrid`，并重新生成对应结果。

## 11. 一句话结论

**PointGroup 只有 `NMS (native)` 行是不使用外部聚类的；`PointGroup + Watershed-3D/MeanShift/HDBSCAN` 行是 hybrid 配置。当前最需要修的是 p26 Table 5 的标签和 p29 efficiency 的 NMS/Watershed-3D 混写。**
