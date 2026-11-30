# Code for the locked-model results of the manuscript

*From Benchmarking to Edge Inference: A comprehensive pipeline for Acute Lymphoblastic Leukemia subtype classification using State-of-the-art architectures* (MDPI *Technologies*, submitted 2026).

This folder adds the scripts used for the reported results on top of the training pipeline of this repository (`train.py` and `prepare_dataset.py` at the repository root, unchanged). The locked checkpoints, per-image predictions, Grad-CAM arrays, and Jetson logs are in the Zenodo archive (DOI to be added); `MANIFEST.sha256` there lists the SHA-256 of every file.

The dataset images are **not** redistributed. Download the public *Blood Cells Cancer (ALL)* dataset (Hosseini et al., *Informatics in Medicine Unlocked* 39, 101244, 2023, doi:10.1016/j.imu.2023.101244).

## Pipeline

| Step | Script | What it does |
|---|---|---|
| 1 | `../prepare_dataset.py --raw_dir <raw> --out_dir <out> --seed 42` | leakage-free grouped split: 2,877 train and 325 test images (51/96/80/98 per class) |
| 2 | `train_locked.py --model <timm name> --seed <42\|43\|44>` | trains one architecture at its locked learning rate, batch size, and dataset ratio (`CONFIG` in the script); grouped 85/15 train/validation split; keeps a copy of the best-by-validation checkpoint, hashes it (`lock.json`), then evaluates the 325 test images once and writes per-image predictions, confusion matrix, ROC curves, and Grad-CAM arrays |
| 3 | `run_all.sh` | the 8 architectures x 3 seeds |
| 4 | `aggregate.py <runs> <out>` | accuracy (Wilson interval, mean and SD over seeds), per-class table, exact McNemar with Holm correction, calibration (ECE, Brier), figures |
| 5 | `gradcam_quant.py` | deletion/insertion faithfulness against a same-resolution random map, scale-bar corner share, and blanking test |
| 6 | `prep_jetson.py` | ONNX export (opset 17, batch 1), test inputs, and reference logits for the Jetson |
| 7 | `run_locked8.sh`, `bench_baselines.py`, `jetson/trt_g.py`, `jetson/summarize_locked8.py` | TensorRT builds, parity, latency, and power on a Jetson Orin Nano; PyTorch and ONNX Runtime baselines |
| 8 | `jetson/deit_variants.py` | the DeiT-III export variants (explicit attention) used to fix its TensorRT engines |

The scripts were run in a container with the repository root and the data mounted at `/w`; set `PYTHONPATH` to the repository root so that `import train` and `import prepare_dataset` resolve, for example `PYTHONPATH=.. python train_locked.py --model efficientvit_b0 --seed 42`.

## Notes

- Single training runs are not bit-for-bit reproducible, so a rerun will not match the reported accuracies exactly.
- `train_locked.py` differs from `train.py` on purpose: a grouped 85/15 split instead of `GroupKFold`, resize-only validation, a deep-copied best checkpoint, and one test evaluation after the checkpoint is hashed.
- Training environment: NVIDIA RTX 5000 Ada, PyTorch 2.4.1 (CUDA 12.1), timm 1.0.29, Albumentations 2.0.8. Jetson: Orin Nano, JetPack 6 (L4T R36.4.7), TensorRT 10.3, MAXN_SUPER power mode.
- Pretrained weights are the default `timm` weights of each model. Seven are Apache-2.0 or MIT; the ConvNeXt V2-Tiny weights are CC BY-NC 4.0, so fine-tuned ConvNeXt V2-Tiny checkpoints are non-commercial.
