#!/usr/bin/env python3
"""Run on the training workstation, from the folder that holds train.py (paths as in prep_jetson.py).
Writes calib_<model>.npy for the seven other locked models: 32 images per class from the train_files of that model's
own seed-42 run, fixed seed, never validation or test images (asserted). The final locked models are those of runs_v3: the checkpoint hash of
each run must be the one of pack.json, the list written with the ONNX files of the Jetson. usage: prep_calib.py NEW_OUT_DIR [runs] [split] [pack.json]"""
import hashlib, json, os, sys, types

import numpy as np
from PIL import Image

MODELS = ["efficientnet_b0", "xception41", "convnextv2_tiny", "swin_tiny_patch4_window7_224", "inception_v4",
          "nextvit_base", "deit3_base_patch16_224"]


def sha(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def pick(lock, classes, split, test_hashes):
    by = [[f for f in lock["train_files"] if f"/{c}/" in f] for c in classes]
    if min(map(len, by)) < 32:
        sys.exit(f"{lock.get('model')}: fewer than 32 training images in a class: "
                 f"{dict(zip(classes, map(len, by)))}; nothing written")
    rng = np.random.default_rng(0)
    files = [str(f) for members in by for f in rng.choice(members, 32, replace=False)]
    hashes = {sha(f) for f in files}
    assert not set(files) & set(lock["val_files"]) and not hashes & {sha(f) for f in lock["val_files"]}, "validation image"
    assert not hashes & test_hashes, "test image selected"
    assert all(os.path.abspath(f).startswith(os.path.abspath(f"{split}/train") + os.sep) for f in files), "not under train/"
    return files


def main(argv):
    if not 1 <= len(argv) <= 4:
        sys.exit(__doc__)
    out, runs, split, pack = (argv + ["/w/runs_v3", "/w/split_out", "/w/jetson_pack_v3/pack.json"][len(argv) - 1:])[:4]
    for n in ("wandb", "seaborn"):
        sys.modules.setdefault(n, types.ModuleType(n))
    sys.path.append(os.getcwd())
    import train as T  # the training code: same class order and evaluation transform as the locked runs

    classes = T.get_class_names(f"{split}/train")
    assert len(classes) == 4, classes
    eval_tf = T.get_transforms()[1]
    test = [os.path.join(d, f) for d, _, fs in os.walk(f"{split}/test") for f in fs
            if f.lower().endswith((".jpg", ".jpeg", ".png"))]
    assert len(test) == 325, f"{len(test)} test images, expected 325"
    test_hashes = {sha(f) for f in test}
    chosen, engines = {}, {r["model"]: r["sha256"] for r in json.load(open(pack))}
    for m in MODELS:  # every check for every model before the first file is written
        with open(f"{runs}/{m}/seed42/lock.json") as f:
            lock = json.load(f)
        assert lock["checkpoint_sha256"] == engines[m] == sha(f"{runs}/{m}/seed42/best.pt"), f"{m}: not the model of the engines"
        chosen[m] = pick(lock, classes, split, test_hashes)
    os.makedirs(out)  # a new folder: fails rather than overwrite
    for m, files in chosen.items():
        x = np.stack([eval_tf(Image.open(f).convert("RGB")).numpy() for f in files]).astype(np.float32)
        assert x.shape == (128, 3, 224, 224) and x.min() >= 0 and x.max() <= 1
        np.save(f"{out}/calib_{m}.npy", x)
        print(f"calib_{m}.npy: 128 images, 32 per class", flush=True)
    with open(f"{out}/calib_manifest.json", "w") as f:
        json.dump({m: [os.path.relpath(p, f"{split}/train") for p in files] for m, files in chosen.items()}, f, indent=1)


if __name__ == "__main__":
    main(sys.argv[1:])
