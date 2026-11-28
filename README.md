[![DOI](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.24625778-blue.svg)](https://doi.org/10.5281/zenodo.24625777)
# TopoVesselNet — executable research implementation

Independent implementation of the supplied manuscript, **A Topology Preserving and Uncertainty Aware Deep Learning Framework for Robust Retinal Vessel Segmentation in Heterogeneous Fundus Images** (TopoVesselNet). This repository contains source code, not a trained clinical product. See `IMPLEMENTATION_NOTES.md` for every material interpretation, deviation, and verification limit. All metrics and graphs are generated from actual predictions; no manuscript performance numbers are used as outputs.

## 1. Installation

Python 3.10–3.12 recommended. Linux/CUDA is recommended for production runs; CPU and Windows can run the smoke test. Create a clean virtual environment, install a matching accelerator-enabled PyTorch/Torchvision pair from <https://pytorch.org/get-started/locally/> if necessary, then install the remaining requirements:

```bash
cd TopoVesselNet
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -c "import torch,torchvision; print(torch.__version__,torchvision.__version__,torch.cuda.is_available())"
python -m pytest -q tests
python run.py --threads 2 smoke --out smoke_output --report
```

The smoke command creates **synthetic** retinal-like fixtures, trains the small test architecture for one epoch in each stage, evaluates twenty synthetic test images, and generates a small report. It needs neither network access nor a GPU. The default research configuration uses the real ConvNeXt-Tiny backbone at 512×512 and requires pretrained ImageNet-1K weights (downloaded by Torchvision). It does not silently fall back to random weights. Do not use the `tiny_test` backbone, `cpu_debug.yaml`, or `colab_pilot.yaml` to report the manuscript's final experimental results.

## 2. Obtain the original datasets

Dataset files and pretrained checkpoints are **not bundled**. Obtain them under their original terms and keep images and first-observer binary vessel masks paired correctly.

| Dataset | Official source | Expected contents |
| --- | --- | --- |
| DRIVE | <https://drive.grand-challenge.org/> | 40 images, 20 training and 20 official test, first-observer vessel masks, FOV masks |
| STARE | <https://cecas.clemson.edu/~ahoover/stare/probing/index.html> | 20 original PPM fundus images, AH and VK vessel annotations |
| CHASE_DB1 | <https://researchinnovation.kingston.ac.uk/en/datasets/chasedb1-retinal-vessel-reference-dataset-4/> | 28 images from 14 subjects; first and second manual vessel masks |

**DRIVE test annotation access:** The official challenge may not provide test masks directly in every download. Obtain authorized original expert annotations independently before local quantitative evaluation. The loader fails on missing masks; it never substitutes predictions or fabricates reference masks. Do not use a random split of the 40 images to bypass the official protocol.

Typical layouts (folder names within each dataset are searched recursively):

```text
datasets/
  DRIVE/
    training/images/21_training.tif ...
    training/1st_manual/21_manual1.gif ...
    training/mask/21_training_mask.gif ...
    test/images/01_test.tif ...
    test/1st_manual/01_manual1.gif ...
    test/mask/01_test_mask.gif ...
  STARE/
    images/im0001.ppm ...
    labels-ah/im0001.ah.ppm ...
    labels-vk/im0001.vk.ppm ...
  CHASE_DB1/
    Image_01L.jpg
    Image_01L_1stHO.png
    Image_01L_2ndHO.png
    Image_01R.jpg ...
```

If your downloaded layout differs, construct a complete CSV using `configs/manifest_template.csv` as a schema (three example rows only, not data). Required columns are `dataset,image_id,subject_id,image,mask`; optional columns are `fov,mask2`. Relative paths resolve against the input CSV's directory. Use the official integer IDs 01–40 for DRIVE; set the same subject ID for both CHASE eyes. First-observer masks must be grayscale binary, not color-coded artery/vein visualizations. FOVs for STARE and CHASE are derived from the original image if not supplied. Inspect them before committing to final experiments.

```bash
# Automatic discovery:
python run.py prepare --root datasets --out data/manifest.csv
# OR explicit manifest:
python run.py prepare --manifest my_manifest.csv --out data/manifest.csv
# Inspect fixed training/validation/test partitions:
python run.py splits --manifest data/manifest.csv --out data/splits
```

`prepare` checks all 88 images, paths, paired shapes, nonempty vessel masks, dataset counts, CHASE subject counts, duplicate image hashes, and records SHA-256 hashes of inputs. Use `--allow-partial` only when piloting with one dataset (the full suite needs all three). Split definitions are saved per run. For DRIVE the fixed split is train 21–36, validation 37–40, test 01–20. For STARE, each fold has 13 train/3 validation/4 test. CHASE uses five subject-level folds and two validation subjects. Original STARE/CHASE fold assignments were not supplied, so new deterministic partitions are used.

## 3. Full main-model experiment

```bash
# Full production configuration; start with DRIVE, one seed.
python run.py train --manifest data/manifest.csv --out results/within/topovesselnet_A09/DRIVE/fold0/seed17 --target DRIVE --seed 17 --device cuda --resume
# Load checkpoint and infer on an individual image (no reference annotation needed):
python run.py infer --run results/within/topovesselnet_A09/DRIVE/fold0/seed17 --image datasets/DRIVE/test/images/01_test.tif --fov datasets/DRIVE/test/mask/01_test_mask.gif --out inference_example --device cuda
```

Training defaults match the manuscript's major settings: 512×512, four-image batch, 150 epochs maximum, five-epoch LR warm-up, ten-epoch graph warm-up, AdamW, backbone LR 1e-5, new components LR 1e-4, early stopping by validation clDice, 40 refinement epochs, 10 MC passes, 64×64 patches. Full training uses the frozen Stage-1 model to produce Stage-2 priors. The best validation-selected checkpoint of each stage is saved, and the final binary threshold is chosen only from validation predictions. The output directory has both `*_best.pt` and `*_last.pt` checkpoints, training history, split manifests, `run.json`, test image metrics, native calibre metrics, uncertainty curves, prediction NPZs, and hardware profiling. `--resume` resumes unfinished jobs using matching configuration and skips completed jobs.

The default batch of 4 plus two independently augmented views is memory-intensive; an RTX A6000-class 48 GB GPU is preferred. Actual CUDA memory requirements are unverified. For initial T4/Colab development use `--config configs/colab_pilot.yaml`; the reduced batch/epoch settings change the experiment and must be disclosed. The default production configuration must be used for final comparative results. `configs/default.yaml` contains the hyperparameters and explicit assumptions.

## 4. All research experiments

```bash
# Generate a 730-job manifest without training anything:
python run.py matrix --suite all --out results/job_matrix.csv
# Full proposed model, five seeds × fixed folds (55 training jobs):
python run.py suite --manifest data/manifest.csv --out results --suite proposed --device cuda --resume
# Baselines, ablations, and leave-one-dataset-out (or --suite all):
python run.py suite --manifest data/manifest.csv --out results --suite baselines --device cuda --resume
python run.py suite --manifest data/manifest.csv --out results --suite ablation --device cuda --resume
python run.py suite --manifest data/manifest.csv --out results --suite lodo --device cuda --resume
# Run transfers, all extra evaluations, and generate measured tables and figures:
python run_postprocess.py --root results --manifest data/manifest.csv --device cuda --report-out reports
# Regenerate report alone:
python run.py report --root results --out reports
```

Job matrix: 55 proposed within-dataset jobs, 605 baseline jobs, 40 additional DRIVE ablations, 30 LODO jobs (alignment on/off). DRIVE-trained full models are reused for DRIVE→STARE and DRIVE→CHASE. Each full proposed-model job includes both training stages. `--start` and `--limit` allow running a subset of the selected suite on a separate machine (use disjoint ranges, and merge run folders without overwriting). `--skip-profile` skips profiling but does not create fake values. Do not combine separate exploratory runs in the same report root, as duplicate seed/fold/image records are rejected. Full evaluation is many GPU training jobs, not a short notebook session.

One individual experiment example:

```bash
python run.py train --manifest data/manifest.csv --out ablation_demo/A05 --ablation A05 --target DRIVE --seed 17 --device cuda
python run.py train --manifest data/manifest.csv --out lodo_demo/CHASE --mode lodo --target CHASE_DB1 --seed 17 --device cuda
# Single trained model additional analyses:
python run.py extras --run results/within/topovesselnet_A09/DRIVE/fold0/seed17 --kind all --device cuda
python run.py transfer --run results/within/topovesselnet_A09/DRIVE/fold0/seed17 --manifest data/manifest.csv --out transfer_demo --device cuda
```

`--no-domain` disables GRL/domain alignment in LODO while retaining identical balanced batches. No target images (labelled or unlabelled) are included in source training. DRIVE official test images are excluded even when DRIVE is a source domain; the official 20 test images are used when DRIVE is the target. Test thresholds are frozen. The extra threshold sensitivity evaluation records validation and test outputs for 0.10, 0.15, 0.20, 0.25, raw variance 0.0045 and no refinement, without choosing from test results.

## 5. Baselines and comparison caveat

All 11 named baseline families have runnable **independent binary-segmentation adaptations**, with documented losses and manuscript-selected learning rates, not exact copies of original source. `unet`, `attention_unet`, `unetpp`, `cenet`, `sa_unet`, `iternet`, `transunet`, `swin_unet`, `resunetpp`, `tffm`, `ugir`. Their architecture and pretraining may differ from the authors' exact implementations. In particular TransUNet uses a ResNet-50 and a compact Transformer rather than the original ImageNet-21K R50-ViT-B/16 checkpoint; Swin uses Torchvision Swin-T and a convolutional skip decoder; TFFM is a latent cosine-kNN graph binary adaptation; UGIR uses entropy-gated shared-weight iterative refinement. **Do not describe these outputs as faithful official reproductions without verifying them against original code.** The TFFM source/paper are at <https://tffm-module.github.io/> and <https://arxiv.org/abs/2601.19136>; UGIR DOI 10.1109/ACCESS.2026.3715539. For publication-grade baseline reproduction, replace adapters with the verified official implementations under the same data protocol. An external model interface is available: a Python module on `PYTHONPATH` exposing `build_model(config)` returning an `nn.Module` whose forward accepts RGB B×3×H×W and returns B×1×H×W logits or a list of logits; set `external_module` in a YAML and run with `--model external`. The default external loss is BCE+Dice; customize `baseline_loss` for its authentic objective. Record all repository commits and adaptation details. No official third-party code is redistributed here.

## 6. Generated outputs and provenance

`reports/summary_long.csv` contains measured means, sample SD, t-based 95% confidence intervals and sample counts. For CV, every seed is pooled over all five out-of-fold test folds before computing across-seed SD. `per_seed.csv` and `all_image_metrics.csv` retain the source values. Wilcoxon paired tests average matched seeds per image and use subject-level pairs for CHASE; report raw and Holm-adjusted p-values plus rank-biserial effect sizes. Comparisons with only partial runs should be considered exploratory, not manuscript-ready. F1 and Dice are identical under a shared binary aggregation convention. No hardcoded manuscript statistics appear in the calculation.

| Manuscript requirement | Code/output |
| --- | --- |
| Table 5, Figure 7 | `table05_segmentation*`, `fig07_segmentation.png`, per-seed/CI CSV |
| Tables 6, 6a; Figure 8 | `table06_baselines*`, `table06a_training_runs.csv`, `fig08_*` |
| Table 7; Figures 9–10 | `table07_topology*`, `fig09_*`, `fig10_*` |
| Tables 8, 8a, 8b; Figure 11 | `table08_ablation*`, `table08a_ablation_tests.csv`, `table08b_per_run.csv`, `fig11_*` |
| Tables 9, 9a | `table09_transfer*`, `table09a_alignment*`, alignment tests |
| Table 10; Figure 12 | `table10_corruption_severity.csv`, `fig12_*` |
| Tables 11, 11a; Figures 13–14 | `table11_uncertainty*`, `tables10_11a_extras.csv`, `fig13_*`, `fig14_*` |
| Table 12; Figure 15 | `table12_calibre.csv`, `fig15_*` |
| Figures 4–6, 16–18 | `data_*`, `fig16_*`, `fig17_*`, `fig18_*` from saved predictions |
| Table 13; Figure 19 | `table13_profile*`, `fig19_latency.png` |
| Table 14; Figure 20 | `table14_baseline_tests.csv`, paired statistics (effect sizes and deltas) |
| Table 15; Figure 21 | Literature-based qualitative comparison; not a training metric, must be checked separately against cited papers. |



## 7. File map

- `topovesselnet/data.py`: input manifests, splits, preprocessing, augmentation, targets and controlled corruptions.
- `model.py`: ConvNeXt-Tiny, local encoder, ASPP, gated fusion, explicit sparse GAT, GRL, main decoder and refinement U-Net.
- `losses.py`: Dice, focal, boundary/skeleton/coarse supervision, soft clDice, aligned cross-view loss.
- `refine.py`: MC dropout, uncertainty maps, connected components, 7-channel crops, frozen caches and blending.
- `engine.py`: training, checkpointing, inference, metrics persistence and profiling.
- `baselines.py`: eleven standalone binary segmentation reference adapters.
- `metrics.py`: pixel-level, structural, calibration, risk–coverage, calibre, statistical functions.
- `experiments.py`: job matrix, corruption, threshold sensitivity and transfers.
- `report.py`: measured-only statistical aggregation, tables and figures.
- `run.py` / `run_postprocess.py`: reproducible command-line entry points.
- `notebooks/TopoVesselNet_Colab.ipynb`: guided Colab execution interface.
- `tests/`: automated tests, including graph-gradient and leakage checks.
- `validation/`: local test logs.

