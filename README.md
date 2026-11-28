[![DOI](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.24625778-blue.svg)](https://doi.org/10.5281/zenodo.24625777)

# TopoVesselNet

**TopoVesselNet: A Topology-Preserving and Uncertainty-Aware Deep Learning Framework for Robust Retinal Vessel Segmentation in Heterogeneous Fundus Images**

TopoVesselNet is a deep learning framework for retinal vessel segmentation that integrates global feature extraction, multi-scale local feature learning, topology-aware graph processing, uncertainty estimation, and selective regional refinement.

The framework combines ConvNeXt-Tiny, dilated residual feature extraction, multi-scale feature fusion, graph attention, Monte Carlo dropout, and uncertainty-guided refinement to improve vessel segmentation accuracy, structural connectivity, and robustness across heterogeneous fundus images.

## Key Features

- Global feature extraction using ConvNeXt-Tiny.
- Multi-scale local feature extraction using dilated residual convolution blocks.
- Global-local feature alignment and gated fusion.
- Atrous Spatial Pyramid Pooling (ASPP).
- Topology-aware graph construction and Graph Attention Networks (GAT).
- Differentiable graph feature propagation and spatial integration.
- Multi-scale vessel segmentation decoder.
- Auxiliary boundary and skeleton prediction.
- Cross-view consistency learning.
- Domain adaptation using Gradient Reversal Layer (GRL).
- Monte Carlo dropout-based uncertainty estimation.
- Uncertainty-guided regional refinement.
- Multi-stage training and optimization.
- Cross-dataset evaluation.
- Robustness evaluation under image corruptions.
- Comprehensive segmentation, topology, calibration, and uncertainty metrics.
- Automated experiment management, statistical analysis, and reporting.

## Architecture

TopoVesselNet consists of the following major components:

1. Input preprocessing and augmentation.
2. Global feature extraction using ConvNeXt-Tiny.
3. Multi-scale local feature extraction using dilated residual blocks.
4. Global-local feature alignment and fusion.
5. Topology-aware graph construction and graph attention.
6. Multi-scale decoder for vessel segmentation.
7. Auxiliary boundary, skeleton, and coarse vessel prediction.
8. Monte Carlo dropout-based uncertainty estimation.
9. Uncertainty-guided regional refinement.

### Global Feature Extraction

The global branch uses ConvNeXt-Tiny pretrained on ImageNet-1K to extract hierarchical feature representations.

The feature stages contain 96, 192, 384, and 768 channels.

### Local Feature Extraction

The local branch uses a multi-resolution residual encoder with the following configurations:

- Resolutions: 512 × 512, 256 × 256, 128 × 128, and 64 × 64.
- Feature channels: 32, 64, 128, and 256.
- Stage-3 dilation rates: 1, 2, and 4.
- Stage-4 dilation rates: 1, 3, and 5.

### Feature Alignment and Fusion

Global and local feature representations are spatially aligned and projected into compatible feature spaces.

The deepest feature representations are projected to 256 channels, aligned at 32 × 32 resolution, and concatenated into a 512-channel representation.

ASPP produces a 256-channel feature representation, followed by multi-scale decoder processing and gated feature fusion.

### Topology-Aware Graph Processing

The graph-processing component incorporates vessel connectivity and structural information into feature learning.

The graph is constructed from coarse vessel predictions and skeleton representations. Graph nodes and edges are generated using spatial proximity and orientation constraints.

Graph features are processed using a Graph Attention Network and integrated into the spatial feature representation through differentiable feature propagation and spatial integration.

### Multi-Scale Decoder

The decoder progressively reconstructs spatial representations at resolutions of 64 × 64, 128 × 128, 256 × 256, and 512 × 512.

The decoder incorporates fused global, local, and graph-enhanced representations to generate vessel segmentation predictions.

### Auxiliary Prediction Heads

The framework includes the following prediction heads:

- Vessel segmentation.
- Boundary prediction.
- Skeleton prediction.
- Coarse vessel prediction.
- Domain classification when domain adaptation is enabled.

### Uncertainty Estimation

Monte Carlo dropout is used to estimate predictive uncertainty through multiple stochastic inference passes.

The framework calculates the mean vessel prediction and predictive variance to identify uncertain segmentation regions.

### Regional Refinement

Uncertainty-guided refinement identifies challenging vessel regions and processes selected image patches using a dedicated refinement network.

The refined predictions are integrated with the original segmentation using uncertainty-weighted blending.

## Repository Structure

```text
TopoVesselNet/
│
├── configs/
│   ├── default.yaml
│   ├── colab_pilot.yaml
│   ├── cpu_debug.yaml
│   └── manifest_template.csv
│
├── notebooks/
│   └── TopoVesselNet_Colab.ipynb
│
├── tests/
│   └── test_core.py
│
├── validation/
│   ├── environment.txt
│   ├── unit_tests.txt
│   └── validation_logs.txt
│
├── topovesselnet/
│   ├── __init__.py
│   ├── baselines.py
│   ├── cli.py
│   ├── data.py
│   ├── engine.py
│   ├── experiments.py
│   ├── losses.py
│   ├── metrics.py
│   ├── model.py
│   ├── refine.py
│   ├── report.py
│   └── utils.py
│
├── run.py
├── run_postprocess.py
├── requirements.txt
└── README.md
```

## Requirements

- Python 3.10–3.12
- PyTorch
- Torchvision
- NumPy
- OpenCV
- SciPy
- scikit-image
- scikit-learn
- pandas
- Matplotlib
- PyYAML
- tqdm
- Pillow
- pytest

A CUDA-enabled GPU is recommended for full-scale training and evaluation. CPU execution is supported for testing, debugging, and inference.

## Installation

### 1.Clone the Repository

```bash
git clone https://github.com/Saba-250/TopoVesselNet

```

### 2. Create a Virtual Environment

### 3. Activate the Virtual Environment

### 4. Upgrade pip

### 5. Install PyTorch and Torchvision

### 6. Install Project Dependencies

### 7. Verify the Installation

### 8. Run Automated Tests

## Datasets

TopoVesselNet supports the following retinal vessel segmentation datasets.

| Dataset | Number of Images | Number of Subjects | Annotations |
|---|---:|---:|---|
| DRIVE | 40 | 40 | Vessel segmentation masks |
| STARE | 20 | 20 | AH and VK vessel annotations |
| CHASE_DB1 | 28 | 14 | First- and second-observer vessel annotations |

### DRIVE Dataset

Official dataset:

https://drive.grand-challenge.org/

DRIVE contains 40 fundus images, including 20 training images and 20 official test images.

The official training and testing partitions are maintained.

### STARE Dataset

Dataset:

https://cecas.clemson.edu/~ahoover/stare/probing/index.html

STARE contains retinal fundus images and vessel annotations from multiple observers.

### CHASE_DB1 Dataset

Dataset:

https://researchinnovation.kingston.ac.uk/en/datasets/chasedb1-retinal-vessel-reference-dataset-4/

CHASE_DB1 contains 28 retinal images from 14 subjects, including left- and right-eye images with vessel annotations.


## Dataset Preparation

### Automatic Dataset Discovery

```bash
python run.py prepare --root datasets --out data/manifest.csv
```

### Using an Explicit Manifest

```bash
python run.py prepare --manifest my_manifest.csv --out data/manifest.csv
```

### Generate Dataset Partitions

```bash
python run.py splits --manifest data/manifest.csv --out data/splits
```

The preparation process validates:

- Dataset image availability.
- Image and mask paths.
- Image and mask dimensions.
- Vessel mask validity.
- Dataset image counts.
- Subject identifiers.
- Duplicate image hashes.
- Dataset integrity.
- Input file hashes.

## Dataset Partitioning

### DRIVE

The official dataset partition is maintained.

| Partition | Image IDs |
|---|---|
| Training | 21–36 |
| Validation | 37–40 |
| Testing | 01–20 |

### STARE

Five-fold subject-level cross-validation is used.

| Partition | Images per Fold |
|---|---:|
| Training | 13 |
| Validation | 3 |
| Testing | 4 |

### CHASE_DB1

Five-fold subject-level cross-validation is used.

Subject-level partitioning is maintained to ensure that left- and right-eye images from the same subject remain within the same partition.

## Configuration

The project includes the following configuration files:

| Configuration | Description |
|---|---|
| `configs/default.yaml` | Full model and experimental configuration |
| `configs/colab_pilot.yaml` | Reduced-resource execution configuration |
| `configs/cpu_debug.yaml` | CPU debugging and testing configuration |

The configuration files define:

- Model architecture.
- Training parameters.
- Optimization settings.
- Augmentation strategies.
- Loss functions and weights.
- Graph construction parameters.
- Uncertainty estimation.
- Refinement parameters.
- Evaluation settings.

For full experiments, use:

```bash
--config configs/default.yaml
```

Reduced-resource configurations may modify batch size, training epochs, and other experimental settings.

## Model Training

### Train TopoVesselNet on DRIVE

```bash
python run.py train \
    --manifest data/manifest.csv \
    --out results/within/topovesselnet_A09/DRIVE/fold0/seed17 \
    --target DRIVE \
    --seed 17 \
    --device cuda \
    --resume
```

### Train Using CPU

```bash
python run.py train \
    --manifest data/manifest.csv \
    --out results/DRIVE_cpu \
    --target DRIVE \
    --seed 17 \
    --device cpu
```

### Resume Training

```bash
python run.py train \
    --manifest data/manifest.csv \
    --out results/within/topovesselnet_A09/DRIVE/fold0/seed17 \
    --target DRIVE \
    --seed 17 \
    --device cuda \
    --resume
```

The training pipeline supports:

- Stage-1 segmentation training.
- Stage-2 refinement training.
- Validation-based model selection.
- Early stopping.
- Learning-rate scheduling.
- Mixed-precision training.
- Gradient clipping.
- Checkpoint saving.
- Training-history recording.
- Automatic experiment resumption.

The best validation-selected checkpoint and the latest checkpoint are saved separately.

## Model Inference

Inference can be performed on an individual fundus image using a trained model.

```bash
python run.py infer \
    --run results/within/topovesselnet_A09/DRIVE/fold0/seed17 \
    --image datasets/DRIVE/test/images/01_test.tif \
    --fov datasets/DRIVE/test/mask/01_test_mask.gif \
    --out inference_example \
    --device cuda
```

The inference pipeline produces vessel segmentation predictions and associated outputs.

Reference vessel annotations are not required for inference.

## Complete Experimental Evaluation

### Generate the Experiment Matrix

```bash
python run.py matrix --suite all --out results/job_matrix.csv
```

### Proposed Model Experiments

```bash
python run.py suite \
    --manifest data/manifest.csv \
    --out results \
    --suite proposed \
    --device cuda \
    --resume
```

### Baseline Experiments

```bash
python run.py suite \
    --manifest data/manifest.csv \
    --out results \
    --suite baselines \
    --device cuda \
    --resume
```

### Ablation Experiments

```bash
python run.py suite \
    --manifest data/manifest.csv \
    --out results \
    --suite ablation \
    --device cuda \
    --resume
```

### Leave-One-Dataset-Out Evaluation

```bash
python run.py suite \
    --manifest data/manifest.csv \
    --out results \
    --suite lodo \
    --device cuda \
    --resume
```

### Post-Processing and Report Generation

```bash
python run_postprocess.py \
    --root results \
    --manifest data/manifest.csv \
    --device cuda \
    --report-out reports
```

### Regenerate Reports

```bash
python run.py report --root results --out reports
```

## Additional Experiments

### Individual Ablation Experiment

```bash
python run.py train \
    --manifest data/manifest.csv \
    --out ablation_demo/A05 \
    --ablation A05 \
    --target DRIVE \
    --seed 17 \
    --device cuda
```

### Leave-One-Dataset-Out Experiment

```bash
python run.py train \
    --manifest data/manifest.csv \
    --out lodo_demo/CHASE \
    --mode lodo \
    --target CHASE_DB1 \
    --seed 17 \
    --device cuda
```

### Additional Evaluation

```bash
python run.py extras \
    --run results/within/topovesselnet_A09/DRIVE/fold0/seed17 \
    --kind all \
    --device cuda
```

### Cross-Dataset Transfer

```bash
python run.py transfer \
    --run results/within/topovesselnet_A09/DRIVE/fold0/seed17 \
    --manifest data/manifest.csv \
    --out transfer_demo \
    --device cuda
```

## Experimental Components

The framework supports:

- Within-dataset evaluation.
- Cross-validation.
- Cross-dataset transfer.
- Leave-One-Dataset-Out evaluation.
- Domain adaptation.
- Ablation studies.
- Baseline comparisons.
- Image corruption robustness.
- Uncertainty evaluation.
- Threshold sensitivity analysis.
- Regional refinement analysis.
- Vessel calibre analysis.
- Computational profiling.
- Statistical comparisons.

## Baseline Models

The implementation includes the following baseline architectures:

| No. | Model |
|---:|---|
| 1 | U-Net |
| 2 | Attention U-Net |
| 3 | U-Net++ |
| 4 | CE-Net |
| 5 | SA-UNet |
| 6 | IterNet |
| 7 | TransUNet |
| 8 | Swin-UNet |
| 9 | ResUNet++ |
| 10 | TFFM |
| 11 | UGIR |

All baseline models are implemented with compatible binary segmentation interfaces and can be evaluated using the same dataset partitions and evaluation pipeline.

## Evaluation Metrics

### Segmentation Metrics

- Accuracy.
- Sensitivity.
- Specificity.
- Precision.
- F1-score.
- Dice coefficient.
- Intersection over Union (IoU).
- ROC-AUC.
- Precision–Recall AUC.

### Topological Metrics

- clDice.
- Centreline Dice.
- Connectivity.
- Junction detection.
- Endpoint error.
- Isolated-component analysis.

### Uncertainty and Calibration Metrics

- Expected Calibration Error (ECE).
- Risk–Coverage.
- Area Under the Risk–Coverage Curve (AURC).
- Uncertainty–Error Spearman correlation.
- Predictive variance.
- Refinement coverage.

### Regional Refinement Metrics

- Hard-region Dice before refinement.
- Hard-region Dice after refinement.
- Hard-region clDice before refinement.
- Hard-region clDice after refinement.
- Refinement area.
- Uncertainty-based region selection.

### Vessel Calibre Analysis

- Thin-vessel segmentation performance.
- Medium-vessel segmentation performance.
- Thick-vessel segmentation performance.
- Native-resolution vessel calibre measurements.

### Computational Metrics

- Model parameters.
- Inference latency.
- GPU memory consumption.
- Computational profiling.

## Robustness Evaluation

The framework supports robustness evaluation under multiple image corruption conditions.

| Corruption | Severity Levels |
|---|---|
| Gaussian noise | 3 |
| Gaussian blur | 3 |
| Gamma adjustment | 3 |
| Contrast modification | 3 |
| Illumination variation | 3 |
| JPEG compression | 3 |

Corruption experiments evaluate segmentation performance under varying image-quality conditions.

## Reproducibility

The framework incorporates reproducibility mechanisms including:

- Fixed random seeds.
- Deterministic dataset partitioning.
- Consistent preprocessing.
- Configuration-based experiment management.
- Dataset integrity checks.
- Input file hashing.
- Checkpoint management.
- Training-history recording.
- Experiment metadata.
- Validation-based model selection.
- Automated metric calculation.
- Structured result storage.

Multiple experiments can be executed independently and resumed when compatible configurations and output directories are maintained.



## Citation

If you use TopoVesselNet in your research, please cite the corresponding publication when available.

```bibtex
@article{topovesselnet,
  title={TopoVesselNet: A Topology-Preserving and Uncertainty-Aware Deep Learning Framework for Robust Retinal Vessel Segmentation in Heterogeneous Fundus Images},
  year={2026}
}
```
