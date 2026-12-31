# Code of the analyses added in the first revision (R1)

*Deep Learning Classification of Acute Lymphoblastic Leukemia Subtypes Using Grouped Cross-Validation and Optimized Edge Inference on an Embedded GPU Platform* (MDPI *Technologies*, first revision, December 2026).

These scripts add analyses and experiments to `../paper_technologies_v2/`, which holds the code of the locked models. The locked models, their configuration, and their test results did not change. The scripts are the same files as in the folder `scripts` of Supplementary File S5 of the article, which also holds their results. File S5 and the raw output of the training runs (`revision_runs.zip`) are in the Zenodo record (version 2.3: https://doi.org/10.5281/zenodo.25818376).

The dataset images are **not** redistributed. Download the public *Blood Cells Cancer (ALL)* dataset (Hosseini et al., *Informatics in Medicine Unlocked* 39, 101244, 2023, doi:10.1016/j.imu.2023.101244).

## What each script does

| Topic | Scripts | In the article |
|---|---|---|
| Index, hashes, 224 x 224 arrays, and keypoints of the 3,242 images | `b0_extract.py` | input of the other scripts |
| Images that show the same field, wholly or in part | `b7_capture_series.py`, `b8_field_links.py`, `b9_field_groups.py`, `b10_link_sensitivity.py` | Sections 3.1.2, 3.1.3, 4.5; Table 2 |
| Identity groups, hash threshold, and tests by group | `b1_groups_threshold.py`, `a1_test_statistics.py` | Sections 3.1.3, 3.4, 4.3; Table 9 |
| The architectures on identical folds | `a2_cv_equal_data_and_selection.py` | Section 4.1; Table 6 |
| DERMS-R against other selection rules, NetScore, TOPSIS, and a Pareto front | `a3_dermsr_vs_alternatives.py`, `a5_macs_224.py`, `a6_four_methods.py`, `c2_rstar_by_assignment.py` | Sections 3.4, 4.2; Table 7 |
| The same classifiers on fixed features under four split rules | `b12_frozen_features.py`, `b11_split_rules.py` | Section 4.5; Table 11 |
| Scale bar, background, and leukocytes | `cellmask.py`, `b3_stain_vs_morphology.py`, `b4_locked_model_evidence.py`, `b5_background_without_outlines.py`, `b6_probe_same_images.py`, `b14_scale_bar_types.py`, `b15_scale_bar_exchange.py`, `b16_outline_control.py`, `b18_mask_area.py`, `b19_exchange_without_bar.py`, `b20_exchange_intervals.py` | Sections 4.6, 6.3; Tables 12, 21 |
| Images on which the locked models were trained and validated | `b17_locked_subsets.py` | Sections 3.3, 4.3 |
| Training of the additional networks: nested cross-validation (E1), split rules (E2), parts of the image (E4), whole training set (E5) | `training/` | Sections 3.3, 3.4 |
| Analysis of these networks | `b21_finetuned_control.py` to `b26_nested_by_part.py` | Sections 4.1, 4.5, 4.6; Tables 6, 11, 13; Figure 12 |
| Measurements on the Jetson Orin Nano: INT8 engines, power modes, continuous run, complete requests | `jetson/` (see its `README.md`), `a4_jetson_november.py`, `c8_jetson_december.py` | Sections 3.5, 4.7.4, 4.7.6; Tables 16, 18, 19 |
| Checks made after the text had been read against the results | `b27_robustness_checks.py` | Sections 3.5, 4.2, 4.3, 4.5 |
| Tables, figures, and compact copies of the training runs | `c1_tables.py`, `c3_masking_table.py`, `c4_split_rules_table.py`, `c5_masking_figure.py`, `c6_block_figure.py`, `c7_pack_runs.py` | Figures 12 (`c6`) and 13 (`c5`) |

Order: b0, b7, b8, b9, b10, b1, a1, a2, a3, a5, a6, c2, b3, b4, b5, b14, b15, b16, b18, b19, b20, b6, b12, b11, b17, a4, b21 to b27, and the remaining c scripts. The header of each script gives its inputs, its command, and whether the analysis was planned before the results were seen. Scripts that draw other figures, and their inputs, are listed in `../paper_technologies_v2/README.md` on GitHub and in the README of the Zenodo record.

## Inputs that are not in this folder

| File | Where |
|---|---|
| `train.py`, `prepare_dataset.py` | root of this repository |
| `train_locked_v3.py`, `trt_g.py` | `../paper_technologies_v2/`, `../paper_technologies_v2/jetson/` |
| `selection.json`, `rstar.json`, `groups_train.json`, `cv_seed0.csv` to `cv_seed2.csv` | Supplementary File S2, or `results_and_analysis.zip` on Zenodo (folder `cross_validation`) |
| `runs/<model>/seed<k>/`, `jetson_locked8_table.csv`, `derms_r_by_architecture_ratio.csv`, `accuracy_by_seed.csv` | `results_and_analysis.zip` on Zenodo |
| `image_index.csv`, `groups_all.json`, `test_identity_groups.json`, `field_links.csv`, `field_groups.json`, `blocks.json`, `selection_methods.csv`, `macs_224.csv`, `original_test_322.txt` | Supplementary File S5 (results of b0, b1, b9, a3, and a5, and the test list of the original split) |
| `control_runs.csv`, `control_predictions.csv`, `nested_*.csv`, `e5/` | `revision_runs.zip` on Zenodo (output of `training/`) |
| `x224.npy`, `sift.npz` | made from the public images by `b0_extract.py` |
| checkpoints of the locked models | Zenodo (ConvNeXt V2-Tiny, CC BY-NC: https://doi.org/10.5281/zenodo.24850564) |

The raw logs of the Jetson sessions are not published. The checkpoints of the additional networks are not archived.

## Training runs

`training/run_gpu.sh` holds the exact command of every run and describes the folder that it expects. The training scripts look for `train.py`, `prepare_dataset.py`, `train_locked_v3.py`, and `cellmask.py` in the folders listed in the environment variable `HELPERS`, separated by colons:

```bash
export HELPERS=<repository>:<repository>/paper_technologies_v2:<repository>/paper_technologies_r1
```

`e5_full_data.py` is the only training script that reads the 325 test images. Its 24 models came after the test results of the locked models had been seen. All of them are reported, and none was used to choose anything.

## Environment

- Training scripts: the environment of the locked models, `../paper_technologies_v2/requirements-locked.txt` (Python 3.11, PyTorch 2.4.1, timm 1.0.29, scikit-learn 1.7.2), on an NVIDIA RTX 5000 Ada.
- Analyses: Python 3.11, NumPy 1.26, pandas, scikit-learn 1.9.1, OpenCV; PyTorch 2.4.1 and timm 1.0.29 for b4, b5, b12, b15, b16, and b19. a5 ran with Python 3.10, PyTorch 2.0.1, and timm 1.0.29.
- Jetson: Orin Nano, JetPack 6 (L4T R36.4.7), TensorRT 10.3. `jetson/power_modes.sh` changes the power mode of the device, which also resets its clocks; read `jetson/README.md` first.
- Single training runs are not bit-for-bit reproducible.
