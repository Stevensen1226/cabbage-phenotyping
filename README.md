# Cabbage Point Cloud Phenotyping

Research code for instance segmentation and phenotyping of densely planted cabbage from 3D point clouds.

The repository contains the ADPV post-processing pipeline, semantic-segmentation adapters, instance clustering and refinement, trait calculation, evaluation utilities, baseline training code, and reusable configuration files.

## Code Overview

| Path | Purpose |
|---|---|
| `main.py` | Run the preprocessing, segmentation, refinement, and trait pipeline for one point cloud. |
| `train.py` | Train the semantic-segmentation backbone on processed point blocks. |
| `evaluate.py` | Evaluate segmentation, instance, runtime, and trait metrics on a directory or dataset split. |
| `cabbage_pheno/preprocess/` | Statistical outlier removal, ground filtering, and point-cloud cleaning. |
| `cabbage_pheno/segmentation/` | PointNet2, RandLA-Net, PointNeXt, and PointGroup integration utilities. |
| `cabbage_pheno/instance/` | Watershed-3D, MeanShift, HDBSCAN, component refinement, and fragment reassignment. |
| `cabbage_pheno/traits/` | Plant-level plant height, crown diameter, volume, and compactness estimation. |
| `cabbage_pheno/service/` | End-to-end pipeline and evaluation entry points. |
| `cabbage_pheno/viz/` | Point-cloud visualization helpers. |
| `configs/` | Model, preprocessing, clustering, and evaluation configurations. |
| `tools/` | Data preparation, inference, evaluation, benchmark, and diagnostic scripts. |
| `RandLANet_Ours/`, `PointNet2_Ours/` | Training and inference code for the corresponding backbones. |
| `SoftGroup-main/`, `SoftGroup_Ours/` | SoftGroup source and project-specific integration code. |

## Installation

```bash
git clone https://github.com/Stevensen1226/cabbage-phenotyping.git
cd cabbage-phenotyping
pip install -r requirements.txt
pip install -e .
```

PyTorch and a compatible CUDA environment are required for the deep-learning components. PointGroup and SoftGroup CUDA extensions must be compiled according to their upstream instructions.

## Input Data

The pipeline accepts `.ply` or `.pcd` point clouds. For evaluation and trait comparison, point-wise annotations use:

```text
x y z r g b semantic instance
```

Label convention:

```text
semantic = 0  -> background or non-cabbage
semantic = 1  -> cabbage
instance = -1 -> background
instance >= 1 -> individual plant ID
```

Raw data, model checkpoints, and prepared training blocks are not stored in Git.

## Usage

### Run one point cloud

```bash
python main.py \
  --input path/to/scene.ply \
  --config configs/randla_watershed3d_ransac025.yaml
```

### Evaluate a folder or dataset split

```bash
python evaluate.py \
  --input path/to/test_data \
  --config configs/randla_watershed3d_ransac025.yaml \
  --split test \
  --output output/evaluation.json
```

### Train the semantic backbone

```bash
python train.py \
  --data_path data/processed_blocks \
  --save_path models/best_model.pth \
  --epochs 50 \
  --batch_size 8
```

Training data should be prepared as point blocks using `tools/prepare_data.py` or an equivalent exporter. Review the selected YAML configuration before training because model paths, class settings, preprocessing thresholds, and clustering parameters are configuration-dependent.

### Generate intermediate pipeline outputs

```bash
python tools/generate_steps.py \
  --input path/to/scene.ply \
  --config configs/randla_watershed3d_ransac025.yaml \
  --steps all \
  --out_dir output/scene_steps
```

## Configuration

- `configs/default.yaml`: base pipeline configuration.
- `configs/default_hdbscan.yaml`: HDBSCAN clustering configuration.
- `configs/default_meanshift.yaml`: MeanShift clustering configuration.
- `configs/randla_watershed_dpvis_tuned.yaml`: tuned RandLA-Net and Watershed-3D refinement configuration.
- `configs/default_pg_native_dpvis.yaml`: PointGroup-native proposal refinement configuration.

Paths in YAML files are relative to the repository root unless stated otherwise. Update model checkpoint and data paths for the local environment before running.

## Outputs

Typical runtime outputs are written under `output/`:

- cleaned and semantic-segmentation point clouds;
- coarse and refined instance labels;
- per-plant trait tables;
- evaluation JSON files and benchmark statistics;
- visualization files for pipeline diagnostics.

Large generated outputs, caches, checkpoints, and datasets are excluded by `.gitignore`.

## Related Technical Documentation

- `docs/point_cloud_pipeline.md`
- `docs/pointgroup_setup.md`
- `docs/pointgroup_modes.md`
- `docs/fragment_detection_formula.md`
- `docs/valley_cut_formula.md`
- `docs/loss_function.md`
- `docs/ground_truth_cloudcompare.md`
- `docs/Materials_and_Methods.md`

## Dataset

The released dataset is available from the GitHub release page:

- https://github.com/Stevensen1226/cabbage-phenotyping/releases/tag/v1.0.0

## Citation

If this code is useful in academic work, cite the associated cabbage point-cloud phenotyping paper. Bibliographic information will be updated after publication.

## Contact

Zhiping Zhang  
Yangzhou University  
zhangzp@yzu.edu.cn
