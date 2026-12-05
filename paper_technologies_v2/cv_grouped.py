"""Grouped 5-fold cross-validation of Stage 2, rerun under the corrected protocol.

Differences from the Stage 2 runs of train.py (see Sec. 3.3 of the manuscript):
  * only the training folder is read; the script has no test-directory argument;
  * groups are the hash-linked groups of prepare_dataset.py (file-name identifier, md5, 16x16 phash
    within Hamming distance 6, within each class), also for the ratio subsampling;
  * validation images only receive the resize;
  * the primary fold assignment (cv_seed 0) is StratifiedGroupKFold without shuffling, because the unshuffled
    GroupKFold of Stage 2 leaves one validation fold with a single class at r=0.10 once the groups are
    hash-linked; cv_seed 1 and 2 are shuffled GroupKFold assignments;
  * the fold accuracy is still the best validation accuracy over the epochs (best_val_acc), and the
    last-epoch accuracy is logged too.

Every finished fold is appended to the CSV at once, and folds already in the CSV are skipped, so the
run can be restarted.

Usage (inside the training image, train folder mounted read-only):
    python cv_grouped.py --train_dir /data/train --out /w/cv_out/cv_seed0.csv [--cv_seed 0] [--grid locked|full]
"""
import argparse, copy, csv, gc, hashlib, json, os, random, sys, time, types
from collections import defaultdict

for name in ("wandb", "seaborn"):                       # train.py imports them at module level
    sys.modules.setdefault(name, types.ModuleType(name))

import numpy as np, torch, torch.nn as nn, torch.optim as optim, timm, sklearn
import albumentations
import imagehash
from PIL import Image
from torch.utils.data import DataLoader, Subset
from sklearn.model_selection import GroupKFold, StratifiedGroupKFold
import train as T

# model: (lr, batch) locked in Stage 1 -- Table tab:hp of the manuscript
LOCKED = {
    "efficientnet_b0": (1e-3, 64), "efficientvit_b0": (1e-5, 32), "xception41": (1e-4, 32),
    "convnextv2_tiny": (1e-4, 64), "swin_tiny_patch4_window7_224": (1e-5, 32),
    "inception_v4": (1e-4, 64), "nextvit_base": (1e-5, 32), "deit3_base_patch16_224": (1e-5, 64),
}
GRID_LR, GRID_BATCH = (1e-3, 1e-4, 1e-5), (32, 64)
RATIOS = (0.1, 0.25, 0.5, 1.0)
COLS = ["model", "ratio", "fold", "lr", "batch", "best_val_acc", "val_acc_last", "best_epoch",
        "best_val_loss", "n_train", "n_val", "groups_train", "groups_val", "n_subset", "cv_seed",
        "seconds", "phase"]


class UF:
    def __init__(self, n): self.p = list(range(n))
    def find(self, x):
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]; x = self.p[x]
        return x
    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb: self.p[ra] = rb


def hash_groups(ds, cache, size=16, thr=6):
    """Hash-linked group label of every image of ds (same rule as prepare_dataset.py), cached as JSON."""
    keys = [os.path.relpath(p, os.path.dirname(os.path.dirname(ds.images[0]))) for p in ds.images]
    if os.path.exists(cache):
        c = json.load(open(cache))
        if c["keys"] == keys:
            return c["groups"]
    groups = [None] * len(ds.images)
    for cls_idx in sorted(set(ds.labels)):
        idx = [i for i, l in enumerate(ds.labels) if l == cls_idx]
        md5s, ph = [], []
        for i in idx:
            with open(ds.images[i], "rb") as fh: md5s.append(hashlib.md5(fh.read()).hexdigest())
            ph.append(imagehash.phash(Image.open(ds.images[i]).convert("RGB"), hash_size=size))
        uf = UF(len(idx))
        by_base, by_md5 = defaultdict(list), defaultdict(list)
        for k, i in enumerate(idx):
            by_base[T.base_id(os.path.basename(ds.images[i]))].append(k)
            by_md5[md5s[k]].append(k)
        for b in (by_base, by_md5):
            for ks in b.values():
                for k in ks[1:]: uf.union(ks[0], k)
        for a in range(len(idx)):
            for b in range(a + 1, len(idx)):
                if uf.find(a) != uf.find(b) and ph[a] - ph[b] <= thr:
                    uf.union(a, b)
        for k, i in enumerate(idx):
            groups[i] = f"{cls_idx}/{uf.find(k)}"
    json.dump(dict(keys=keys, groups=groups), open(cache, "w"))
    return groups


def seed_all(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train_dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--cv_seed", type=int, default=0, help="0: StratifiedGroupKFold (no shuffle); s>0: GroupKFold(shuffle, random_state=s)")
    ap.add_argument("--grid", choices=["locked", "full"], default="locked")
    ap.add_argument("--config_json", help="selection.json: run only the (lr, batch) it lists for each model")
    ap.add_argument("--models", nargs="*", default=list(LOCKED))
    ap.add_argument("--ratios", nargs="*", type=float, default=list(RATIOS))
    ap.add_argument("--folds", nargs="*", type=int, default=[1, 2, 3, 4, 5])
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    dev = "cuda"
    os.makedirs(os.path.dirname(a.out), exist_ok=True)

    class_names = T.get_class_names(a.train_dir)
    train_tf, eval_tf = T.get_transforms()
    ds_train = T.CustomDataset(a.train_dir, class_names, train_tf)       # augmented view
    ds_eval = T.CustomDataset(a.train_dir, class_names, eval_tf)         # resize-only view, same files
    assert ds_train.images == ds_eval.images
    ds_train.groups = hash_groups(ds_train, os.path.join(os.path.dirname(a.out), "groups_train.json"))
    ds_eval.groups = ds_train.groups
    y_all, g_all = np.array(ds_train.labels), np.array(ds_train.groups)
    print(f"{len(y_all)} train images, {len(set(g_all))} hash-linked groups, "
          f"{len(set(T.infer_group_id(p) for p in ds_train.images))} file-name groups", flush=True)

    done = set()
    if os.path.exists(a.out):
        for r in csv.DictReader(open(a.out)):
            done.add((r["model"], float(r["ratio"]), int(r["fold"]), float(r["lr"]), int(r["batch"])))
    new = not os.path.exists(a.out)
    fh = open(a.out, "a", newline=""); w = csv.DictWriter(fh, COLS)
    if new: w.writeheader(); fh.flush()
    print(f"torch {torch.__version__} timm {timm.__version__} albumentations {albumentations.__version__} "
          f"sklearn {sklearn.__version__} imagehash {imagehash.__version__}", flush=True)

    for model_name in a.models:
        if a.config_json:
            c = json.load(open(a.config_json))["config"][model_name]; cfgs = [(c["lr"], c["batch"])]
        else:
            cfgs = ([LOCKED[model_name]] if a.grid == "locked"
                    else [(lr, b) for lr in GRID_LR for b in GRID_BATCH])
        for ratio in a.ratios:
            sub, sel = T.apply_dataset_ratio(ds_train, ratio, seed=42)    # group-preserving, hash-linked groups
            ys, gs = y_all[sel], g_all[sel]
            kf = StratifiedGroupKFold(n_splits=5) if a.cv_seed == 0 else GroupKFold(n_splits=5, shuffle=True, random_state=a.cv_seed)
            for fold, (tr_rel, va_rel) in enumerate(kf.split(np.zeros(len(sel)), ys, gs), 1):
                assert not (set(gs[tr_rel]) & set(gs[va_rel]))
                assert len(set(ys[tr_rel])) == 4 and len(set(ys[va_rel])) == 4, "a class is missing from a fold"
                if fold not in a.folds: continue
                tr_idx, va_idx = sel[tr_rel], sel[va_rel]
                for lr, bs in cfgs:
                    if (model_name, ratio, fold, lr, bs) in done: continue
                    t0 = time.time(); seed_all(42 + fold + 100 * a.cv_seed)
                    kw = dict(batch_size=bs, num_workers=a.workers, pin_memory=True)
                    tl = DataLoader(Subset(ds_train, tr_idx), shuffle=True, **kw)
                    vl = DataLoader(Subset(ds_eval, va_idx), shuffle=False, **kw)
                    model = timm.create_model(model_name, pretrained=True, num_classes=len(class_names)).to(dev)
                    opt = optim.Adam(model.parameters(), lr=lr)
                    sched = optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=0.5, patience=3)
                    crit = nn.CrossEntropyLoss(); scaler = torch.amp.GradScaler("cuda")
                    best, best_ep, best_loss, last = -1.0, 0, 0.0, 0.0
                    for ep in range(a.epochs):
                        T.train_epoch(model, tl, crit, opt, dev, scaler)
                        vloss, vacc, *_ = T.val_epoch(model, vl, crit, dev)
                        sched.step(vloss); last = vacc
                        if vacc > best: best, best_ep, best_loss = vacc, ep + 1, vloss
                    row = dict(model=model_name, ratio=ratio, fold=fold, lr=lr, batch=bs, best_val_acc=best,
                               val_acc_last=last, best_epoch=best_ep, best_val_loss=best_loss,
                               n_train=len(tr_idx), n_val=len(va_idx), groups_train=len(set(g_all[tr_idx])),
                               groups_val=len(set(g_all[va_idx])), n_subset=len(sel), cv_seed=a.cv_seed,
                               seconds=round(time.time() - t0, 1), phase="cv_grouped")
                    w.writerow(row); fh.flush()
                    print(f"{model_name} r={ratio} fold {fold} lr={lr} bs={bs}: best val {best:.4f} (ep {best_ep}) "
                          f"last {last:.4f} in {row['seconds']}s", flush=True)
                    del model, opt, tl, vl, sched, scaler; gc.collect(); torch.cuda.empty_cache()
    print("ALL DONE", flush=True)


if __name__ == "__main__":
    main()
