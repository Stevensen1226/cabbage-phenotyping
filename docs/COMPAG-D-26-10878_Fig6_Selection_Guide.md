# Figure 6 最终选例与标注说明

## 1. 最终选例

Figure 6 只使用固定测试队列中的场景。最终主图与全场景补充图采用以下三个簇：

| 簇 | 场景 | 植株 ID | 株数 | 用途 |
|---|---|---|---:|---|
| K1 | cloudR12 | P001、P002、P003 | 3 | 主图与全场景补充图 |
| K2 | cloudR2 | P003、P004、P005 | 3 | 主图与全场景补充图 |
| K3 | cloudR14 | P003、P004、P005、P006 | 4 | 主图与全场景补充图 |

唯一结果源：

- `revision_data/final_v6_ransac/Fig6_final_selection_20261129.csv`
- `revision_data/final_v6_ransac/fig6_full_scene_final_20261129/ANNOTATION_MANIFEST.csv`
- `revision_data/final_v6_ransac/fig6_full_scene_final_20261129/CROP_WINDOWS.csv`

## 2. 主图列与标注

主图统一显示 5 列：

1. GT instances
2. RandLA-Net Base
3. RandLA-Net ADPV
4. PointGroup Base
5. PointGroup ADPV

标注要求：

- 行标题写明簇编号、场景 ID、植株 ID 和株数。
- GT 与预测使用同一实例颜色映射；未匹配点保持浅灰。
- 蓝色轮廓表示 Base 漏检、ADPV 恢复的植株。
- 红色轮廓表示 Base 匹配、ADPV 丢失的植株。
- 黄色虚线框表示仍然存在的粘连或欠分割区域。
- 各面板使用完全相同的裁剪范围、相机视角、点大小和比例尺。
- 每个面板右下角只保留 matched 计数，逐株 IoU 放入补充表。

## 3. 全场景补充图

全场景图必须保留完整场景背景和原始 RGB，只高亮目标粘连植株，并用虚线框标出主图对应裁剪区域。不得只展示裁剪后的点云，以便编辑核查所选样本确实来自固定测试场景。

对应文件：

- `revision_data/final_v6_ransac/fig6_full_scene_final_20261129/cloudR12_08_FullScene_Annotated.ply`
- `revision_data/final_v6_ransac/fig6_full_scene_final_20261129/cloudR2_08_FullScene_Annotated.ply`
- `revision_data/final_v6_ransac/fig6_full_scene_final_20261129/cloudR14_08_FullScene_Annotated.ply`

## 4. 图注

**Figure 6.** Qualitative instance recovery for adhered cabbage plants in the fixed test split at the frozen ADPV setting `0.25 m / 0.985`. Rows show K1 (cloudR12; P001–P003), K2 (cloudR2; P003–P005), and K3 (cloudR14; P003–P006). Columns show GT, RandLA-Net Base, RandLA-Net ADPV, PointGroup Base, and PointGroup ADPV. All scenes and plants belong to the six fixed test scenes and were not used for training or model selection. The whole-scene annotation corresponding to these exact regions is provided as Supplementary Figure Sx.

## 5. 检查标准

1. 图中每个场景和植株都能由 `Fig6_final_selection_20261129.csv` 追溯。
2. 主图裁剪窗口与 `CROP_WINDOWS.csv` 一致。
3. 全场景图与 `ANNOTATION_MANIFEST.csv` 一致。
4. 不包含训练或验证场景。
5. 图注明确这是固定测试集上的定性示例，不用于宣称广泛泛化。