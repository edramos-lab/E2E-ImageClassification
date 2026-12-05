"""Build the archive package for the models reported in the revised manuscript (locked set 3). Nothing is uploaded or published.
Reads ~/all_locked/runs_v3 (24 locked runs), cv_out (grid), an_v3, logs_v3, stage_v3 (code and analysis mirrored from the repository).
Writes ~/all_locked/zenodo_release_v3/upload/ : code.zip, results_and_analysis.zip, gradcam_arrays.zip, checkpoints_seed{42,43,44}.tar
(7 models each), checkpoints_convnextv2_tiny_CC-BY-NC.tar, MANIFEST.sha256, README.md."""
import os, json, hashlib, zipfile, tarfile, shutil, glob, time
H = os.path.expanduser("~/all_locked"); RUNS = f"{H}/runs_v3"; ST = f"{H}/stage_v3"; RA = f"{ST}/review_analysis"; PF = f"{H}/paper_files"
OUT = f"{H}/zenodo_release_v3"; UP = f"{OUT}/upload"
shutil.rmtree(UP, ignore_errors=True); os.makedirs(UP, exist_ok=True)
MODELS = ["efficientnet_b0", "efficientvit_b0", "xception41", "convnextv2_tiny", "swin_tiny_patch4_window7_224", "inception_v4", "nextvit_base", "deit3_base_patch16_224"]
LIC = {"efficientnet_b0": ("efficientnet_b0.ra_in1k", "Apache-2.0"), "efficientvit_b0": ("efficientvit_b0.r224_in1k", "Apache-2.0"),
       "xception41": ("xception41.tf_in1k", "Apache-2.0"), "convnextv2_tiny": ("convnextv2_tiny.fcmae_ft_in22k_in1k", "CC-BY-NC-4.0"),
       "swin_tiny_patch4_window7_224": ("swin_tiny_patch4_window7_224.ms_in1k", "MIT"), "inception_v4": ("inception_v4.tf_in1k", "Apache-2.0"),
       "nextvit_base": ("nextvit_base.bd_in1k", "Apache-2.0"), "deit3_base_patch16_224": ("deit3_base_patch16_224.fb_in1k", "Apache-2.0")}
SEEDS = [42, 43, 44]
def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""): h.update(b)
    return h.hexdigest()

# 0. verify every checkpoint against its lock.json
rows = []
for m in MODELS:
    for s in SEEDS:
        d = f"{RUNS}/{m}/seed{s}"; lk = json.load(open(f"{d}/lock.json")); h = sha(f"{d}/best.pt")
        assert h == lk["checkpoint_sha256"], f"hash mismatch {m} seed {s}"
        tr = json.load(open(f"{d}/test_result.json"))
        rows.append(dict(model=m, seed=s, sha256=h, bytes=os.path.getsize(f"{d}/best.pt"), test_correct=tr["n_correct"], test_acc=tr["test_acc"], pretrained_tag=lk["pretrained_tag"],
                         lr=lk["lr"], batch=lk["batch"], ratio=lk["ratio"], n_subset=lk["n_subset"], n_train=lk["n_train"], n_val=lk["n_val"], best_epoch=lk["best_epoch"]))
print("verified", len(rows), "checkpoints against lock.json", flush=True)
json.dump(rows, open(f"{OUT}/checkpoints_index.json", "w"), indent=1)

# 1. code.zip
CODE_H = ["cv_grouped.py", "train_locked_v3.py", "train.py", "prepare_dataset.py", "run_cv.sh", "run_lane.sh", "run_lane2.sh", "run_v3.sh", "prep_jetson_v3.py",
          "deit_export_v3.py", "aggregate.py", "gradcam_quant_v3.py", "build_release_v3.py"]
CODE_R = ["per_image_analysis.py", "rstar_pooled.py", "derms_r_analysis.py", "make_tradeoff3.py", "make_tables_v3.py", "summarize_locked8_v3.py", "run_locked8_v3.sh", "regen_gradcam_grid.py"]
with zipfile.ZipFile(f"{UP}/code.zip", "w", zipfile.ZIP_DEFLATED) as z:
    for c in CODE_H: z.write(f"{H}/{c}", f"code/{c}")
    for c in CODE_R: z.write(f"{RA}/{c}", f"code/{c}")
    z.write(f"{ST}/audit_leakage.py", "code/audit_leakage.py")
    z.write(f"{PF}/jetson/trt_g.py", "code/jetson/trt_g.py"); z.write(f"{PF}/bench_baselines.py", "code/jetson/bench_baselines.py")
    for c in ("train_locked_v2.py", "run_v2.sh", "prep_jetson_v2.py"):
        p = f"{H}/{c}" if os.path.exists(f"{H}/{c}") else f"{RA}/{c}"
        if os.path.exists(p): z.write(p, f"code/superseded_set2/{c}")

# 2. results_and_analysis.zip
SMALL = ["lock.json", "history.json", "test_result.json", "test_predictions.csv", "test_probs.npy", "confusion_matrix.png", "roc_curves.png", "gradcam_grid.png"]
SKIP_RA = {"edits3.py", "edits4.py", "edits5.py", "patch_bib.py", "references.before_review.bib", "containers_running.txt"}
with zipfile.ZipFile(f"{UP}/results_and_analysis.zip", "w", zipfile.ZIP_DEFLATED) as z:
    for m in MODELS:
        for s in SEEDS:
            for f in SMALL:
                p = f"{RUNS}/{m}/seed{s}/{f}"
                if os.path.exists(p): z.write(p, f"runs/{m}/seed{s}/{f}")
    for f in ("lock.json", "test_result.json", "test_predictions.csv"):       # superseded set 2 (defective split), results only
        for m in MODELS:
            for s in SEEDS:
                p = f"{H}/runs_v2/{m}/seed{s}/{f}"
                if os.path.exists(p): z.write(p, f"superseded_set2_defective_split/runs_v2/{m}/seed{s}/{f}")
    z.write(f"{PF}/test_files.txt", "split/test_files.txt"); z.write(f"{OUT}/checkpoints_index.json", "checkpoints_index.json")
    for f in ("cv_seed0.csv", "cv_seed1.csv", "cv_seed2.csv", "groups_train.json", "selection.json"):
        z.write(f"{H}/cv_out/{f}", f"cross_validation/{f}")
    z.write(f"{H}/rstar.json", "cross_validation/rstar.json")
    for f in ("s0.log", "s1.log", "s2.log", "grid.log", "new1.log", "new2.log"): z.write(f"{H}/cv_out/{f}", f"cross_validation/logs/{f}")
    z.write(f"{H}/locked_model_history.csv", "locked_model_history.csv")
    for f in sorted(glob.glob(f"{H}/logs_v3/*")): z.write(f, f"training_logs/{os.path.basename(f)}")
    z.write(f"{H}/gradcam_quant_v3.json", "analysis/gradcam_quant_v3.json")
    for root, _, fs in os.walk(f"{H}/an_v3"):
        for f in fs: z.write(f"{root}/{f}", f"analysis/{os.path.relpath(root, H + '/an_v3')}/{f}".replace("/./", "/"))
    for root, _, fs in os.walk(RA):
        for f in fs:
            if f in SKIP_RA or f.startswith("._"): continue
            z.write(f"{root}/{f}", f"review_analysis/{os.path.relpath(root, RA)}/{f}".replace("/./", "/"))

# 3. gradcam arrays
with zipfile.ZipFile(f"{UP}/gradcam_arrays.zip", "w", zipfile.ZIP_STORED) as z:
    for m in MODELS:
        for s in SEEDS: z.write(f"{RUNS}/{m}/seed{s}/gradcam_test.npz", f"gradcam/{m}/seed{s}/gradcam_test.npz")

# 4. checkpoints
for s in SEEDS:
    with tarfile.open(f"{UP}/checkpoints_seed{s}.tar", "w") as t:
        for m in MODELS:
            if m != "convnextv2_tiny": t.add(f"{RUNS}/{m}/seed{s}/best.pt", f"checkpoints/{m}/seed{s}/best.pt")
with tarfile.open(f"{UP}/checkpoints_convnextv2_tiny_CC-BY-NC.tar", "w") as t:
    for s in SEEDS: t.add(f"{RUNS}/convnextv2_tiny/seed{s}/best.pt", f"checkpoints/convnextv2_tiny/seed{s}/best.pt")

# 5. README
TITLE = "From Benchmarking to Edge Inference: A Comprehensive Pipeline for Acute Lymphoblastic Leukemia Subtype Classification Using State-of-the-Art Architectures"
def acc(m, s): return [r for r in rows if r["model"] == m and r["seed"] == s][0]
tab = "\n".join(f"| {m} | `{LIC[m][0]}` | {LIC[m][1]} | {acc(m,42)['lr']:g} | {acc(m,42)['batch']} | {acc(m,42)['ratio']:.2f} | {100*acc(m,42)['test_acc']:.2f} | `{acc(m,42)['sha256']}` |" for m in MODELS)
readme = f"""# Locked models, predictions, and code (version 2): {TITLE}

This is **version 2** of the archive. It replaces the locked models of version 1, which were trained with learning rates and batch sizes chosen on the original (leaky) image-level partition. Version 2 holds the models reported in the revised manuscript: the learning rate, batch size, and training fraction were chosen with grouped cross-validation on the 2,877 training images only (a 960-fold grid plus two further fold assignments), and each architecture was trained again at that configuration with seeds 42, 43, and 44. **The images of the Blood Cells Cancer (ALL) dataset are not redistributed** (Hosseini et al., Informatics in Medicine Unlocked 39, 101244, 2023, doi:10.1016/j.imu.2023.101244); `split/test_files.txt` lists the 325 test images, and `code/prepare_dataset.py --seed 42` reproduces the grouped split from the public data (2,877 train and 325 test images).

## Files
| File | Content |
|---|---|
| `code.zip` | cross-validation (`cv_grouped.py`), locked training (`train_locked_v3.py`, `run_v3.sh`), analysis, Grad-CAM, ONNX packing, and Jetson benchmark scripts; `superseded_set2/` holds the scripts of the replaced second set |
| `results_and_analysis.zip` | per run (8 models x seeds 42, 43, 44): `lock.json` (configuration, split, SHA-256 of the checkpoint), history, test result, per-image predictions and probabilities, confusion matrix, ROC; `cross_validation/` (the fold results of the grid and of the two additional fold assignments, hash-linked groups, the frozen selection rule and r*); `analysis/` and `review_analysis/` (tables, DERMS-R, McNemar, calibration, group bootstrap, Grad-CAM tests, Jetson logs and table); `locked_model_history.csv` (the three sets of locked models and their test accuracies); `superseded_set2_defective_split/` (results of the replaced second set, no checkpoints); the test file list |
| `gradcam_arrays.zip` | Grad-CAM maps (float16, 325 x 224 x 224) of the 24 runs |
| `checkpoints_seed42.tar`, `_seed43.tar`, `_seed44.tar` | `best.pt` state dicts of seven models for each seed |
| `checkpoints_convnextv2_tiny_CC-BY-NC.tar` | `best.pt` of ConvNeXt V2-Tiny for the three seeds (separate record, see Licenses) |
| `MANIFEST.sha256` | SHA-256 of every file of this record |

## Verify
```
sha256sum -c MANIFEST.sha256
```
The SHA-256 of each checkpoint is also in `runs/<model>/seed<k>/lock.json` (field `checkpoint_sha256`) and in `checkpoints_index.json`. Checkpoints were hashed before the test set was read. Seed 42 is the locked model of each architecture.

## Load a checkpoint
```python
import timm, torch
m = timm.create_model("efficientvit_b0", pretrained=False, num_classes=4)
m.load_state_dict(torch.load("checkpoints/efficientvit_b0/seed42/best.pt", map_location="cpu")); m.eval()
```
Class order: Benign, [Malignant] Pre-B, [Malignant] Pro-B, [Malignant] early Pre-B. Inputs are 224 x 224 RGB images scaled to [0, 1] **without** ImageNet normalization.

## Models (seed 42)
lr and batch size from the grid, r* from the pooled DERMS-R rule (fraction of the training set used), accuracy on the 325 test images.

| Model | Pretrained weights (timm tag) | License of the pretrained weights | lr | Batch | r* | Test acc. (%) | SHA-256 of `best.pt` |
|---|---|---|---|---|---|---|---|
{tab}

## Important notes
- The test set was scored for two earlier sets of locked models before these (set 1: version 1 of this record; set 2: models with a defective validation split, replaced; see `locked_model_history.csv` and Section 3.3 of the manuscript). The test accuracies are therefore not independent of the whole procedure.
- No model was trained on the whole training set under the selected configuration; six models were locked at r* = 0.10 (252 to 288 training images).
- Single training runs are not bit-for-bit reproducible.

## Licenses (as in version 1)
- Code (`code.zip`): MIT. Results, predictions, analysis tables, and Grad-CAM arrays: CC BY 4.0.
- Checkpoints keep the license of their starting weights (Apache-2.0 or MIT for seven models). **The ConvNeXt V2-Tiny pretrained weights are CC BY-NC 4.0, so its checkpoints are non-commercial** and are in a separate record.

## Reproduce
`code/cv_grouped.py` (grid, `--grid full`; fold assignments `--cv_seed`), `code/rstar_pooled.py` (r*), `code/run_v3.sh` with `code/train_locked_v3.py` (24 locked runs), `code/per_image_analysis.py`, `code/aggregate.py`, `code/gradcam_quant_v3.py`, `code/prep_jetson_v3.py`, `code/deit_export_v3.py`, `code/run_locked8_v3.sh` (Jetson).

## Environment
Training: NVIDIA RTX 5000 Ada, Python 3.11, PyTorch 2.4.1 (CUDA 12.1), timm 1.0.29, Albumentations 2.0.8, scikit-learn 1.7.2, imagehash 4.3.2. Jetson: Orin Nano, JetPack 6 (L4T R36.4.7), TensorRT 10.3, MAXN_SUPER mode.
"""
open(f"{UP}/README.md", "w").write(readme)
with open(f"{UP}/MANIFEST.sha256", "w") as mf:
    for f in sorted(os.listdir(UP)):
        if f != "MANIFEST.sha256": mf.write(f"{sha(f'{UP}/{f}')}  {f}\n")
print("done", time.strftime("%H:%M:%S"))
for f in sorted(os.listdir(UP)): print(f"{os.path.getsize(f'{UP}/{f}')/1e6:10.1f} MB  {f}")
