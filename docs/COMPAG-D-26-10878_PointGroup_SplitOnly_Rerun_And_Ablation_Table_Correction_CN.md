# COMPAG-D-26-10878：PointGroup Split-only 补跑与组件消融表修正说明（原稿 Table 5 / 修回稿 Table 4）

> 生成日期：2026-12-04  
> 对应原论文：原 PDF 第 26 页 **Table 5: Ablation results of the DPVIS and kNN-R components**  
> 对应当前修回包：`tables/Table4_ablation.tex`（修回稿新增敏感性表后重排为 Table 4）  
> 固定测试队列：`cloudR2, cloudR5, cloudR9, cloudR12, cloudR14, cloudR18`，共 6 个场景、102 个 GT 植株  
> 固定验证队列：`cloudR3, cloudR6, cloudR16, cloudR20`，共 4 个场景、60 个 GT 植株  
> 固定 ADPV 参数：`min_peak_dist_m = 0.25`，`valley_depth_rel = 0.985`  
> PointGroup checkpoint：`revision_data/runs/retrain_v4/pointgroup/best.pth`

## 0. 结论先行

本次补跑解决的是“组件消融与主结果表不一致”的问题。最终应作如下处理：

1. **表号需要区分版本。** 原论文中该表是 Table 5；当前修回包新增敏感性表后重排为 Table 4。原 PDF 第 24 页正文写的是 “As shown in Table 5”，第 26 页表题为 “Table 5: Ablation results of the DPVIS and kNN-R components”；修回包内应替换 `tables/Table4_ablation.tex`。
2. 主结果表中的 PointGroup “native” 行与组件消融表必须使用同一条测试流水线。该流水线应称为 **PointGroup NMS + WG**，不能简称为纯 PointGroup-NMS。
3. 在同一固定测试集、同一 102 株注册表、同一 checkpoint、同一预处理和同一 KNN-R 评价路径下，修正后的 PointGroup 三态结果为：
   - Base：P=0.5935，R=0.4154，F1=0.4859，mIoU_ins=0.7570，MAE_count=5.67；
   - Split-only：P=0.7697，R=0.8718，F1=0.8151，mIoU_ins=0.7584，MAE_count=3.00；
   - Split+merge：P=0.8605，R=0.9273，F1=0.8904，mIoU_ins=0.7597，MAE_count=2.17。
4. 修正后的 Base 和 Split+merge 与主结果表 PointGroup 行逐项一致，最大绝对差为 `1.11e-16`，属于浮点舍入误差。
5. 原 Table 5 中 PointGroup 的 `0.4045 / 0.7986 / 0.8989` 对应 Watershed/hybrid 配置，不是主结果表使用的 NMS + WG 配置，必须替换。
6. 严格纯 PointGroup-NMS 的结果只能作为补充敏感性分析，不能放进主结果表或组件消融表（原稿 Table 5 / 修回稿 Table 4）：其 F1 为 `0.3373 / 0.5295 / 0.5567`，与主表流水线不一致。

## 1. 为什么会出现不一致

原稿中存在两个容易混淆的配置：

### 1.1 主结果表对应的 PointGroup 路径

主结果表和多株表型评价使用 `revision_data/tools/dump_traits_per_plant.py::process_file`。该路径实际包含：

1. PointGroup 预测语义前景；
2. PointGroup 原生 proposal 经 NMS 选择实例；
3. 对语义前景中未被任何 proposal 分配的 cabbage 点，使用 Watershed-3D 做 gap completion；
4. 再执行由配置控制的 ADPV/GIDM 实例后处理；
5. 使用同一 KNN-R 规则计算实例指标和植株计数误差。

因此，主表中的 “PointGroup native” 不是“纯 NMS”。更准确的名称是：

```text
PointGroup NMS + WG
```

首次出现时应定义为：

```text
NMS + WG denotes NMS-selected PointGroup proposals followed by Watershed-3D gap completion only for semantic-foreground points that remain unassigned after proposal selection.
```

### 1.2 原 Table 5 中错误的 PointGroup 行来源

原 Table 5 的 PointGroup 行：

```text
Base        0.4941 / 0.3474 / 0.4045 / 0.7280 / 5.83
Split-only  0.7594 / 0.8480 / 0.7986 / 0.7364 / 2.50
Split+merge 0.8876 / 0.9137 / 0.8989 / 0.7410 / 1.33
```

这组数值匹配 Watershed/hybrid 配置，而不是主结果表中的 NMS + WG 配置。它不能与主表最后一行同时出现，否则读者会误以为 DPVIS/kNN-R 在不同 PointGroup 上游配置上产生了不同增量。

### 1.3 严格纯 PointGroup-NMS

另一条路径通过：

```text
cabbage_pheno/service/evaluation.py::run_evaluation
segmentation.method = pointgroup
```

该路径只使用 PointGroup 的 NMS proposal，不使用 Watershed gap completion。它与主结果表不是同一配置，因此只能作为补充敏感性分析，用来回答“如果完全不做 gap completion，DPVIS/kNN-R 是否仍有增益”，不能替代主表。

## 2. 固定实验设计

### 2.1 固定测试队列

| 场景 | GT 植株数 |
|---|---:|
| cloudR2 | 8 |
| cloudR5 | 9 |
| cloudR9 | 20 |
| cloudR12 | 30 |
| cloudR14 | 19 |
| cloudR18 | 16 |
| **合计** | **102** |

这 102 株是固定测试注册表，不是每个模型在 Base 与 ADPV 之间都必然能形成 102 对有效表型配对；配对表型分析另有“两侧均匹配且性状有效”的纳入标准。

### 2.2 固定验证队列

`cloudR3`、`cloudR6`、`cloudR16`、`cloudR20`，共 4 个场景、60 个 GT 植株。验证集只用于确认三态趋势和报告非单调现象，不参与根据测试集重新选择 DPVIS 参数。

### 2.3 三个消融状态

- **Base**：不使用 PCA split，不使用 merge-back，不使用 KNN-R；保留 PointGroup NMS + WG 的公共上游。
- **Split-only**：启用 PCA split，不使用 merge-back 和 KNN-R。
- **Split+merge**：启用 PCA split、merge-back、fragment voting 和 KNN-R，即完整 ADPV。

三态使用完全相同的场景、植株注册表、checkpoint、预处理、参数和评价脚本。

## 3. 固定测试集主结果

| 状态 | Precision | Recall | F1 | mIoU_ins | MAE_count |
|---|---:|---:|---:|---:|---:|
| Base | 0.5935 | 0.4154 | 0.4859 | 0.7570 | 5.67 |
| Split-only | 0.7697 | 0.8718 | 0.8151 | 0.7584 | 3.00 |
| Split+merge | 0.8605 | 0.9273 | 0.8904 | 0.7597 | 2.17 |

### 3.1 增量分解

| 对比 | ΔPrecision | ΔRecall | ΔF1 | ΔmIoU_ins | ΔMAE_count |
|---|---:|---:|---:|---:|---:|
| DPVIS：Split-only − Base | +0.1762 | +0.4563 | +0.3292 | +0.0014 | −2.67 |
| kNN-R：Split+merge − Split-only | +0.0908 | +0.0556 | +0.0753 | +0.0013 | −0.83 |
| 总增益：Split+merge − Base | +0.2670 | +0.5119 | +0.4045 | +0.0027 | −3.50 |

解释：

- DPVIS 主要提高 recall 和 F1，说明它解决的是 PointGroup proposal 把相邻甘蓝合并为一个实例所导致的漏分问题。
- kNN-R 主要提高 precision，同时进一步降低计数 MAE，说明它主要回收 split 后产生的碎片。
- 三态的语义 mIoU 在所有场景、所有状态中完全相同，均为 0.7195115582；消融只改变实例后处理，没有改变语义分割结果。
- 表中 `mIoU_ins` 是实例 mIoU，不是语义 mIoU；两者不要混写。

## 4. 逐场景 F1

| 场景 | GT 植株数 | Base | Split-only | Split+merge | Split-only − Base | Split+merge − Split-only |
|---|---:|---:|---:|---:|---:|---:|
| cloudR2 | 8 | 0.5714 | 0.8235 | 1.0000 | +0.2521 | +0.1765 |
| cloudR5 | 9 | 0.5333 | 1.0000 | 1.0000 | +0.4667 | 0.0000 |
| cloudR9 | 20 | 0.4571 | 0.6531 | 0.7234 | +0.1959 | +0.0703 |
| cloudR12 | 30 | 0.3478 | 0.6875 | 0.7188 | +0.3397 | +0.0313 |
| cloudR14 | 19 | 0.6857 | 0.8780 | 0.9000 | +0.1923 | +0.0220 |
| cloudR18 | 16 | 0.3200 | 0.8485 | 1.0000 | +0.5285 | +0.1515 |

逐场景结论：

- Split-only 在 6/6 个场景均提高 F1，没有负场景。
- Split+merge 相对 Split-only 在 5 个场景提高，在 `cloudR5` 持平，没有负场景。
- 总增益在 6/6 个场景均为非负；其中 `cloudR18` 的 F1 提升最大（+0.6800，从 0.3200 到 1.0000），`cloudR5` 也在 split-only 后达到 1.0000。
- 不应把“场景均非负”扩大表述为“对所有田块、作物或未知域均稳定有效”。

## 5. 固定验证集结果

| 状态 | Precision | Recall | F1 | mIoU_ins | MAE_count |
|---|---:|---:|---:|---:|---:|
| Base | 0.2917 | 0.1228 | 0.1726 | 0.5173 | 8.75 |
| Split-only | 0.6393 | 0.8044 | 0.7091 | 0.7245 | 4.50 |
| Split+merge | 0.7475 | 0.8474 | 0.7935 | 0.7452 | 2.25 |

验证集说明：

- 验证集支持“split-only 已经恢复大部分漏检，merge 继续提高 precision/F1”的方向。
- 验证集与测试集使用同一套固定参数，没有根据测试结果重新调参。
- 若正文需要讨论非单调性，应优先引用 PointNeXt-L 验证集的计数 MAE（split-only 1.25，full 2.25），不能声称完整 ADPV 在所有数据集、所有指标上单调最优。

## 6. 组件消融表修正（原稿 Table 5 / 修回稿 Table 4）

### 6.1 原 PointGroup 行

```text
Base        0.4941 / 0.3474 / 0.4045 / 0.7280 / 5.83
Split-only  0.7594 / 0.8480 / 0.7986 / 0.7364 / 2.50
Split+merge 0.8876 / 0.9137 / 0.8989 / 0.7410 / 1.33
```

问题：该组数值与主结果表使用的 NMS + WG 流水线不一致，且原表将上游配置称为 “PointGroup (NMS)”，容易让读者理解为完全没有 Watershed 参与。

### 6.2 修正后的 PointGroup 行

```text
Base        0.5935 / 0.4154 / 0.4859 / 0.7570 / 5.67
Split-only  0.7697 / 0.8718 / 0.8151 / 0.7584 / 3.00
Split+merge 0.8605 / 0.9273 / 0.8904 / 0.7597 / 2.17
```

### 6.3 完整组件消融表建议（测试集）

| Configuration | DPVIS | kNN-R | Precision | Recall | F1 | mIoU_ins | MAE_count |
|---|:---:|:---:|---:|---:|---:|---:|---:|
| PointNeXt-L + Watershed-3D | − | − | 0.5398 | 0.3921 | 0.4527 | 0.6548 | 5.50 |
| PointNeXt-L + Watershed-3D | ✓ | − | 0.6985 | 0.7367 | 0.7154 | 0.7081 | 1.67 |
| PointNeXt-L + Watershed-3D | ✓ | ✓ | 0.7725 | 0.7785 | 0.7746 | 0.7156 | 1.00 |
| PointGroup NMS + WG | − | − | 0.5935 | 0.4154 | 0.4859 | 0.7570 | 5.67 |
| PointGroup NMS + WG | ✓ | − | 0.7697 | 0.8718 | 0.8151 | 0.7584 | 3.00 |
| PointGroup NMS + WG | ✓ | ✓ | 0.8605 | 0.9273 | 0.8904 | 0.7597 | 2.17 |

PointNeXt-L + Watershed-3D 的三行数值未变化；本次只修正 PointGroup 上游配置名称、补全 split-only 状态，并使 Base 与 Split+merge 和主表一致。

### 6.4 组件消融表推荐题注

```text
Controlled Base, split-only, and split-plus-merge ablation at the frozen ADPV setting on the fixed test cohort. PointGroup uses NMS-selected native proposals followed by Watershed-3D gap completion only for semantic-foreground points not assigned by any proposal; PointNeXt-L uses Watershed-3D as its upstream instance segmenter.
```

### 6.5 组件消融表正文替换建议

原正文中的：

```text
PointGroup (NMS)
```

统一改为：

```text
PointGroup NMS + WG
```

首次出现后，正文可表述为：

```text
On the fixed test scenes, for PointGroup NMS + WG, split-only ADPV increased F1 from 0.4859 to 0.8151 and reduced count MAE from 5.67 to 3.00. Adding kNN-R increased F1 to 0.8904 and precision from 0.7697 to 0.8605, while reducing count MAE to 2.17. The Base and split-plus-merge states reproduce the corresponding fixed-cohort main-table row to machine precision.
```

严禁继续使用以下表述，除非明确讨论单独的纯 NMS 敏感性分析：

```text
PointGroup without external clustering
PointGroup with no clustering
```

## 7. 严格纯 PointGroup-NMS 补充敏感性分析

### 7.1 结果

| 状态 | Precision | Recall | F1 | mIoU_ins | MAE_count |
|---|---:|---:|---:|---:|---:|
| Base | 0.7401 | 0.2552 | 0.3373 | 0.8201 | 12.67 |
| Split-only | 0.9500 | 0.4653 | 0.5295 | 0.8132 | 11.50 |
| Split+merge | 0.9815 | 0.4861 | 0.5567 | 0.8087 | 11.33 |

### 7.2 如何解释

- 该路径没有 Watershed gap completion，不重现主结果表的 PointGroup 行。
- 其 F1 明显低于主表 NMS + WG 路径，说明 gap completion 对未分配前景和实例完整性有实质作用。
- 该路径的 mIoU_ins 看似较高，但 recall 很低；mIoU 只在匹配实例上计算，低召回路径可能产生表面较高的 mIoU，不能据此判断整体性能更好。
- 该结果只能放在补充材料或敏感性分析中，不得替换组件消融表。

### 7.3 绝对差异

| 状态 | 主表 NMS + WG 的 F1 | 严格纯 NMS 的 F1 | 主表 − 纯 NMS |
|---|---:|---:|---:|
| Base | 0.4859 | 0.3373 | +0.1486 |
| Split+merge | 0.8904 | 0.5567 | +0.3336 |

## 8. 对论文其他位置的修改要求

### 8.1 摘要与贡献

不要把 PointGroup 行写成“纯 NMS”或“不使用聚类”。建议使用：

```text
PointGroup NMS + WG
```

如果摘要空间有限，可写为：

```text
PointGroup with NMS proposal selection and Watershed-3D gap completion
```

### 8.2 方法部分

必须明确：

- PointGroup NMS proposal 之后仍有一个 Watershed-3D gap-completion 步骤；
- 该步骤只处理语义前景中未被 proposal 分配的点；
- 随后才进入 ADPV/GIDM 的 split、merge 和 KNN-R；
- 严格纯 NMS 仅作为补充敏感性分析，不属于主评价流水线；
- 所有主表、消融和表型结果都使用同一固定测试注册表和同一 checkpoint。

### 8.3 结果部分

- 原稿 Table 5 / 修回稿 Table 4 使用本文件第 6.3 节的修正值。
- 结果正文中的增量应改为：
  - DPVIS：F1 +0.3292，MAE −2.67；
  - kNN-R：F1 +0.0753，MAE −0.83；
  - 总增益：F1 +0.4045，MAE −3.50。
- 逐场景描述应引用第 4 节，不要只写总体平均值。
- 语义 mIoU 与实例 mIoU 必须分开报告。

### 8.4 讨论与结论

建议保留限制性表述：

```text
On the fixed six-scene, 102-plant test cohort, ADPV improved instance recovery for both evaluated baseline pipelines. The gains were non-negative at the scene level for the two selected baselines, but this study does not establish generalization to unseen fields or all clustering algorithms.
```

删除或弱化：

```text
strong generalization capability
universally improves segmentation
```

## 9. Cover Letter 与 Response 可直接使用的英文段落

### 9.1 Cover Letter

```text
We completed the previously missing split-only state for the PointGroup ablation using the same six fixed test scenes, the same 102-plant registry, the same PointGroup checkpoint, the same preprocessing, and the same KNN-R evaluation path. The corrected PointGroup NMS + WG sequence is F1 0.4859 (Base), 0.8151 (split only), and 0.8904 (split + merge), with count MAE 5.67, 3.00, and 2.17. The Base and split + merge values reproduce the corresponding fixed-cohort main-table row to machine precision. We also corrected the configuration label: the PointGroup row now explicitly states that NMS proposals are followed by Watershed-3D gap completion for unassigned foreground points, rather than describing the pipeline as pure NMS. A strict pure-NMS sensitivity analysis is reported separately and is not mixed with the main fixed-cohort results.
```

### 9.2 Response to Editor

```text
We reran the missing split-only state and completed the PointGroup three-state ablation on the same fixed test cohort used for the main table. The full PointGroup row is now 0.4859, 0.8151, and 0.8904 in F1, with MAE 5.67, 3.00, and 2.17. The first and third states reproduce the main-table PointGroup NMS + WG row to machine precision. During this check, we identified that the previous row label conflated NMS proposal selection with the Watershed-3D gap-completion step used for unassigned foreground points. We have corrected the nomenclature throughout the manuscript. A separate strict pure-NMS experiment is included only as a sensitivity analysis because it does not correspond to the fixed-cohort main pipeline.
```

## 10. 复现命令与输出路径

### 10.1 远程环境

```text
工作目录：/home/ylzhang/Cabbage_revision
环境：conda run -n cade
环境变量：PYTHONPATH=.
```

### 10.2 主表一致的测试集补跑

```bash
OUT=revision_data/final_v6_ransac/ablation_main_consistent_20261204
PYTHONPATH=. conda run -n cade python revision_data/tools/eval_process_file_ablation.py \
  --split test --out-dir "$OUT"
```

### 10.3 主表一致的验证集补跑

```bash
OUT=revision_data/final_v6_ransac/ablation_main_consistent_val_20261204
PYTHONPATH=. conda run -n cade python revision_data/tools/eval_process_file_ablation.py \
  --split val --out-dir "$OUT"
```

### 10.4 严格纯 NMS 敏感性分析

```bash
OUT=revision_data/final_v6_ransac/ablation_native_nms_20261204
PYTHONPATH=. conda run -n cade python revision_data/tools/compare_experiments.py \
  --input revision_data/evalaute_test_v2 \
  --configs \
    revision_data/final_v6_ransac/configs/native_nms_ablation_20261204/pointgroup_native_base.yaml \
    revision_data/final_v6_ransac/configs/native_nms_ablation_20261204/pointgroup_native_split_only.yaml \
    revision_data/final_v6_ransac/configs/native_nms_ablation_20261204/pointgroup_native_full.yaml \
  --labels Base Split-only Split+merge \
  --output "$OUT/native_nms_ablation_summary.csv" \
  --per-file-output "$OUT/native_nms_scene_metrics.csv" \
  --json-output "$OUT/native_nms_ablation_results.json"
```

### 10.5 结果文件

主表一致的测试集：

- `revision_data/final_v6_ransac/ablation_main_consistent_20261204/summary.csv`
- `revision_data/final_v6_ransac/ablation_main_consistent_20261204/scene_metrics.csv`
- `revision_data/final_v6_ransac/ablation_main_consistent_20261204/RUN_SUMMARY.json`

主表一致的验证集：

- `revision_data/final_v6_ransac/ablation_main_consistent_val_20261204/summary.csv`
- `revision_data/final_v6_ransac/ablation_main_consistent_val_20261204/scene_metrics.csv`

严格纯 NMS 敏感性分析：

- `revision_data/final_v6_ransac/ablation_native_nms_20261204/native_nms_ablation_summary.csv`
- `revision_data/final_v6_ransac/ablation_native_nms_20261204/native_nms_scene_metrics.csv`
- `revision_data/final_v6_ransac/ablation_native_nms_20261204/native_nms_ablation_results.json`

论文替换表：

- `revision_data/final_v6_ransac/manuscript_replacements_20261204/Table4_ablation_corrected_revised_package.csv`
- `revision_data/final_v6_ransac/manuscript_replacements_20261204/Table4_ablation_corrected_revised_package.tex`
- `revision_data/final_v6_ransac/manuscript_replacements_20261204/Table5_ablation_corrected.csv`（原始表号兼容）
- `revision_data/final_v6_ransac/manuscript_replacements_20261204/Table5_ablation_corrected.tex`（原始表号兼容）
- `revision_data/final_v6_ransac/manuscript_replacements_20261204/TableS_PointGroup_pure_native_nms.csv`
- `revision_data/final_v6_ransac/manuscript_replacements_20261204/TableS_PointGroup_pure_native_nms.tex`

## 11. 最终验收检查

本次结果已按以下条件核查：

1. 固定测试集为 6 个场景、102 个 GT 植株；
2. 固定验证集为 4 个场景、60 个 GT 植株；
3. PointGroup Base 与 Split+merge 同主结果表 PointGroup 行逐指标一致，最大差 `1.11e-16`；
4. 三个消融状态的语义 mIoU 完全相同，说明语义分割没有被实例后处理污染；
5. Split-only 在 6/6 测试场景提高 F1，Split+merge 相对 Split-only 无负场景；
6. 严格纯 PointGroup-NMS 结果已单列，未混入主表和组件消融表；
7. 已核对原论文为 **Table 5**、当前修回包为 **Table 4**；最终 Word/LaTeX 稿必须只保留一个与正文一致的编号，推荐修回包使用 Table 4，并在回复信中说明该表在原稿中为 Table 5；
8. 文档采用 UTF-8 BOM 保存，并已检查不存在替换字符或乱码。

## 12. 一句话修改建议

**保留 PointNeXt-L 三行不变，用 `0.5935 / 0.7697 / 0.8605` 对应的完整 PointGroup NMS + WG 三态替换组件消融表的 PointGroup 行（原稿 Table 5；当前修回包 Table 4），并在正文、Cover Letter 和 Response 中统一解释 NMS 之后的 Watershed gap-completion 步骤；严格纯 NMS 结果只放补充材料。**

