# Code for the locked models of the manuscript (set 3)

*Deep Learning Classification of Acute Lymphoblastic Leukemia Subtypes Using Grouped Cross-Validation and Optimized Edge Inference on an Embedded GPU Platform* (MDPI *Technologies*; earlier title: *From Benchmarking to Edge Inference: A comprehensive pipeline for Acute Lymphoblastic Leukemia subtype classification using State-of-the-art architectures*).

The analyses added in the first revision are in `../paper_technologies_r1/`.

This folder holds the scripts used for the locked models and their results, on top of `train.py` and `prepare_dataset.py` at the repository root (unchanged). It supersedes `../paper_technologies_2026/`, which belongs to the first set of locked models (tag `v1.0-technologies`). The checkpoints, per-image predictions, Grad-CAM arrays, cross-validation CSVs, and Jetson logs are archived on Zenodo (version 2.3: https://doi.org/10.5281/zenodo.25818376; ConvNeXt V2-Tiny, CC BY-NC: https://doi.org/10.5281/zenodo.24850564). `MANIFEST.sha256` there lists the SHA-256 of every file.

The dataset images are **not** redistributed. Download the public *Blood Cells Cancer (ALL)* dataset (Hosseini et al., *Informatics in Medicine Unlocked* 39, 101244, 2023, doi:10.1016/j.imu.2023.101244).

## Pipeline

| Step | Script | What it does |
|---|---|---|
| 1 | `../prepare_dataset.py --seed 42` | grouped split: 2,877 train and 325 test images. No test image is a copy of a training image, but 120 of the 325 share part of their field with one (found in the first revision, `../paper_technologies_r1/`, b8 and b9) |
| 2 | `cv_grouped.py`, `run_cv.sh`, `run_lane.sh`, `run_lane2.sh` | cross-validation on the training folder only, with hash-linked groups (file-name base id, md5, perceptual hash); the 960-fold learning-rate and batch-size grid and the two extra fold assignments |
| 3 | `rstar_pooled.py`, `derms_r_analysis.py` | pooled DERMS-R and the dataset ratio r\* (rule frozen before the extra assignments were run) |
| 4 | `train_locked_v3.py`, `run_v3.sh` | the 8 architectures x 3 seeds at the frozen configuration (`selection.json`, `rstar.json`); the test set is touched once, after the best checkpoint is hashed |
| 5 | `aggregate.py`, `per_image_analysis.py`, `audit_leakage.py` | accuracy with Wilson intervals, McNemar with Holm, group bootstrap, calibration, leakage audit |
| 6 | `gradcam_quant_v3.py`, `regen_gradcam_grid.py` | Grad-CAM deletion/insertion and scale-bar tests |
| 7 | `prep_jetson_v3.py`, `deit_export_v3.py`, `run_locked8_v3.sh`, `jetson/`, `summarize_locked8_v3.py` | ONNX export, TensorRT builds, parity, latency, and power on a Jetson Orin Nano |
| 8 | `make_tradeoff3.py`, `make_tables_v3.py`, `build_release_v3.py` | figures, tables, and the Zenodo package |

`superseded_set2/` holds the scripts of a second set of locked models that was discarded because its train/validation split was defective (validation share of 11-55% instead of 10-20%); it is kept for the record.

## Scripts that draw figures of the article

Figure numbers are those of the first revision. The `.zip` files are in the Zenodo record; `x224.npy` is made from the public images by `../paper_technologies_r1/b0_extract.py`.

| Figure | Script | Input |
|---|---|---|
| 7 (validation accuracy against r) | `derms_r_analysis.py` with `--pooled` | `analysis/rstar_pooled.csv` (`results_and_analysis.zip`) |
| 8 (test accuracy), 11 (reliability diagrams) | `aggregate.py` | folder `runs` (`results_and_analysis.zip`) |
| 9 (confusion matrices), 10 (ROC curves) | `train_locked_v3.py` | drawn at the end of each locked run; the images are in `runs/<model>/seed42/` (`results_and_analysis.zip`) |
| 12 (capture block with most errors) | `../paper_technologies_r1/c6_block_figure.py` | `control_predictions.csv` (`revision_runs.zip`); `blocks.json`, `look.json`, and `image_index.csv` (`File_S5.zip`); `cross_validation/groups_train.json` (`results_and_analysis.zip`); `x224.npy` |
| 13 (modified test images) | `../paper_technologies_r1/c5_masking_figure.py` with `../paper_technologies_r1/b15_scale_bar_exchange.py` | `image_index.csv` and `scale_bar_types.csv` (`File_S5.zip`); folder `runs` (`results_and_analysis.zip`); `x224.npy` |
| 14 (accuracy against latency on the Jetson) | `make_tradeoff3.py` | `review_analysis/v3/jetson_locked8_table.csv` and `review_analysis/v3/agg/accuracy_by_seed.csv` (`results_and_analysis.zip`) |
| 17, 18 (Grad-CAM) | `regen_gradcam_grid.py` | `gradcam_test.npz` (`gradcam_arrays.zip`); `test_predictions.csv` and `test_probs.npy` of the run (`results_and_analysis.zip`); the public images |

## Notes

- Scripts were run in a container with the repository root and the data mounted at `/w` (see `run_v3.sh`); set `PYTHONPATH` to the repository root so that `import train` and `import prepare_dataset` resolve.
- `train_locked_v3.py` reuses the helpers of `train.py`, but not its fold loop: the root `train.py` also scores the test set after every fold, which the locked runs do not do.
- Single training runs are not bit-for-bit reproducible.
- Exact package versions of the locked runs are pinned in `requirements-locked.txt` (the root `requirements.txt` only sets lower bounds and omits `imagehash`; a newer scikit-learn stops the locking script).
- Training environment: NVIDIA RTX 5000 Ada, PyTorch 2.4.1 (CUDA 12.1), timm 1.0.29. Jetson: Orin Nano, JetPack 6 (L4T R36.4.7), TensorRT 10.3, MAXN_SUPER.
- The ConvNeXt V2-Tiny weights are CC BY-NC 4.0, so the fine-tuned ConvNeXt V2-Tiny checkpoints are non-commercial.
