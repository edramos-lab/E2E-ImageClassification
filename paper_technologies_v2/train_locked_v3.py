"""Retrain one architecture at its locked configuration, lock it, evaluate once on the test set, and write
per-image predictions, confusion matrix, ROC curves, classification report and Grad-CAM.

Reuses the helpers of E2E-ImageClassification/train.py (filename groups, group-preserving ratio subsampling,
Albumentations pipeline, epoch loops). The differences from train.py are deliberate:
  * groups are the hash-linked groups of cv_out/groups_train.json (v3), lr/batch from selection.json, r* from rstar.json;
  * v3 split: one StratifiedGroupKFold(7) fold, 10-20% of the subset, all classes on both sides (v2 used GroupShuffleSplit(0.15) over groups, which gave 11-55%);
  * a grouped 85/15 train/validation split of the ratio subset instead of GroupKFold;
  * validation images only get the resize (train.py validates on augmented images);
  * the best-by-validation checkpoint is a deepcopy (train.py keeps live references to the weights);
  * the test set is touched once, after best.pt is written and hashed.
"""
import argparse, copy, hashlib, json, os, random, sys, time, types
from pathlib import Path

# train.py imports wandb and seaborn at module level; neither is needed here
for name in ("wandb", "seaborn"):
    sys.modules.setdefault(name, types.ModuleType(name))

import numpy as np, torch, torch.nn as nn, torch.optim as optim, timm, cv2
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader, Subset
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import (accuracy_score, confusion_matrix, classification_report,
                             roc_curve, auc, matthews_corrcoef)
from sklearn.preprocessing import label_binarize
import train as T

# model: (lr, batch, locked ratio r*) -- lr and batch from selection.json (frozen from the clean 960-fold grid),
# r* from rstar.json (pooled rule of cv_rerun/rstar_rule.md)
_sel = json.load(open("/w/selection.json"))["config"]
_rs = json.load(open("/w/rstar.json"))
CONFIG = {m: (_sel[m]["lr"], _sel[m]["batch"], float(_rs[m])) for m in _sel}
CAM_LAYER = {
    "efficientnet_b0": lambda m: m.blocks[-1], "efficientvit_b0": lambda m: m.stages[-1],
    "xception41": lambda m: m.blocks[-1], "convnextv2_tiny": lambda m: m.stages[-1],
    "swin_tiny_patch4_window7_224": lambda m: m.layers[-1], "inception_v4": lambda m: m.features[-1],
    "nextvit_base": lambda m: m.stages[-1], "deit3_base_patch16_224": lambda m: m.blocks[-1].norm1,
}


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def seed_all(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)


def grouped_split(groups, labels, seed, n_classes=4, lo=0.10, hi=0.20):
    """Validation side = one fold of StratifiedGroupKFold(7, shuffle; 5 or 4 if infeasible) over whole groups, accepted when it holds
    10-20% of the subset's images and all four classes appear on both sides (the retry changes random_state only)."""
    n = len(labels)
    for ns in (7, 5, 4):                 # 5 or 4 folds only when no 7-fold split satisfies the constraint
        for k in range(200):
            sgk = StratifiedGroupKFold(n_splits=ns, shuffle=True, random_state=seed + 1000 * k)
            tr, va = next(sgk.split(np.zeros(n), labels, groups))
            if (lo <= len(va) / n <= hi and len(set(labels[tr])) == n_classes and len(set(labels[va])) == n_classes):
                assert not (set(groups[tr]) & set(groups[va]))
                return tr, va, f"{ns}folds/try{k}"
    raise RuntimeError("no valid grouped split")


def to_nchw(f):
    if f.dim() == 3:                                    # (B, N, C) tokens
        n = f.shape[1]; h = int(round(n ** 0.5))
        if h * h != n: f = f[:, 1:]; h = int(round((n - 1) ** 0.5))
        return f.transpose(1, 2).reshape(f.shape[0], f.shape[2], h, h)
    if f.shape[1] == f.shape[2] and f.shape[3] != f.shape[1]:   # NHWC (Swin)
        return f.permute(0, 3, 1, 2)
    return f


def gradcam_all(model, name, loader, device):
    """Grad-CAM of the predicted class for every image of the loader. Returns cams (N,224,224) in [0,1]."""
    store = {}
    h = CAM_LAYER[name](model).register_forward_hook(lambda m, i, o: store.__setitem__("f", o))
    cams = []
    model.eval()
    for imgs, _ in loader:
        imgs = imgs.to(device).requires_grad_(True)
        out = model(imgs)
        f = store["f"]
        score = out.gather(1, out.argmax(1, keepdim=True)).sum()
        g = torch.autograd.grad(score, f)[0]
        f, g = to_nchw(f.detach()), to_nchw(g)
        w = g.mean(dim=(2, 3), keepdim=True)
        cam = torch.relu((w * f).sum(1)).cpu().numpy()
        for c in cam:
            c = c / (c.max() + 1e-6)
            cams.append(cv2.resize(c.astype(np.float32), (224, 224)))
    h.remove()
    return np.stack(cams)


def cam_grid(path, name, test_ds, cams, probs, y, class_names):
    pred = probs.argmax(1); conf = probs.max(1)
    fig, ax = plt.subplots(4, 4, figsize=(11, 11))
    for r, c in enumerate(range(4)):
        idx = np.where(y == c)[0]
        ok = [i for i in idx[np.argsort(-conf[idx])] if pred[i] == c][:2]
        pick = (ok + [i for i in idx if pred[i] != c])[:2]
        for k, i in enumerate(pick):
            img = np.array(test_ds[i][0].permute(1, 2, 0))
            heat = plt.cm.jet(cams[i])[..., :3]
            ax[r, 2 * k].imshow(np.clip(img, 0, 1)); ax[r, 2 * k + 1].imshow(np.clip(0.6 * img + 0.4 * heat, 0, 1))
            ax[r, 2 * k].set_title(f"{class_names[c][:18]}", fontsize=8)
            ax[r, 2 * k + 1].set_title(f"pred {class_names[pred[i]][:14]} {conf[i]:.2f}", fontsize=8)
        for a in ax[r]: a.axis("off")
    fig.suptitle(f"Grad-CAM, {name} (locked, seed 42): original | overlay", fontsize=11)
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=list(CONFIG))
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--train_dir", default="/w/split_out/train")
    ap.add_argument("--test_dir", default="/w/split_out/test")
    ap.add_argument("--out", default="/w/runs_v3")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--dry", action="store_true", help="print the split and stop (no model, no test folder)")
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    lr, bs, ratio = CONFIG[a.model]
    out = Path(a.out) / a.model / f"seed{a.seed}"; out.mkdir(parents=True, exist_ok=True)
    dev = "cuda"; seed_all(a.seed)
    t0 = time.time()

    class_names = T.get_class_names(a.train_dir)
    train_tf, eval_tf = T.get_transforms()
    ds_train = T.CustomDataset(a.train_dir, class_names, train_tf)       # augmented view
    ds_eval = T.CustomDataset(a.train_dir, class_names, eval_tf)         # resize-only view of the same files
    gj = json.load(open("/w/cv_out/groups_train.json"))                  # hash-linked groups, as in the CV
    assert gj["keys"] == [os.path.relpath(p, a.train_dir) for p in ds_train.images]
    ds_train.groups = ds_eval.groups = gj["groups"]
    sub, sel = T.apply_dataset_ratio(ds_train, ratio, seed=a.seed)
    y_all, g_all = np.array(ds_train.labels), np.array(ds_train.groups)
    tr_rel, va_rel, tries = grouped_split(g_all[sel], y_all[sel], a.seed)
    tr_idx, va_idx = sel[tr_rel], sel[va_rel]
    print(f"{a.model} seed {a.seed}: r*={ratio} subset={len(sel)} train={len(tr_idx)} val={len(va_idx)} "
          f"groups train/val={len(set(g_all[tr_idx]))}/{len(set(g_all[va_idx]))} (split try {tries})", flush=True)

    if a.dry:
        import collections
        print("DRY", a.model, a.seed, "n_subset", len(sel), "n_val", len(va_idx), f"({len(va_idx)/len(sel):.3f})",
              "val classes", dict(collections.Counter(y_all[va_idx])), "train classes", dict(collections.Counter(y_all[tr_idx])), flush=True)
        return
    kw = dict(batch_size=bs, num_workers=a.workers, pin_memory=True)
    tl = DataLoader(Subset(ds_train, tr_idx), shuffle=True, drop_last=False, persistent_workers=True, **kw)
    vl = DataLoader(Subset(ds_eval, va_idx), shuffle=False, **kw)

    model = timm.create_model(a.model, pretrained=True, num_classes=len(class_names)).to(dev)
    tag = f'{model.pretrained_cfg.get("tag")}'
    opt = optim.Adam(model.parameters(), lr=lr)
    sched = optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=0.5, patience=3)
    crit = nn.CrossEntropyLoss(); scaler = torch.amp.GradScaler("cuda")

    best, best_state, best_ep, hist = (-1.0, 1e9), None, -1, []
    for ep in range(a.epochs):
        trl, tra = T.train_epoch(model, tl, crit, opt, dev, scaler)
        vl_loss, vl_acc, *_ = T.val_epoch(model, vl, crit, dev)
        sched.step(vl_loss)
        hist.append(dict(epoch=ep + 1, train_loss=trl, train_acc=tra, val_loss=vl_loss, val_acc=vl_acc,
                         lr=opt.param_groups[0]["lr"]))
        print(f"  ep {ep+1:2d} train {tra:.4f} val {vl_acc:.4f} loss {vl_loss:.4f}", flush=True)
        if (vl_acc, -vl_loss) > (best[0], -best[1]):
            best, best_ep = (vl_acc, vl_loss), ep + 1
            best_state = copy.deepcopy(model.state_dict())
    model.load_state_dict(best_state)

    # ---- lock: write and hash the checkpoint before the test set is read ----
    torch.save(best_state, out / "best.pt")
    lock = dict(model=a.model, seed=a.seed, lr=lr, batch=bs, ratio=ratio, epochs=a.epochs, optimizer="Adam",
                scheduler="ReduceLROnPlateau(0.5,3)", loss="CrossEntropy", amp=True, pretrained_tag=tag,
                n_subset=int(len(sel)), n_train=int(len(tr_idx)), n_val=int(len(va_idx)), split_try=tries,
                best_epoch=best_ep, best_val_acc=best[0], best_val_loss=best[1],
                train_files=[ds_train.images[i] for i in tr_idx], val_files=[ds_train.images[i] for i in va_idx],
                checkpoint_sha256=sha256(out / "best.pt"), locked_at=time.strftime("%Y-%m-%dT%H:%M:%S"),
                torch=torch.__version__, timm=timm.__version__, groups="hash-linked (cv_out/groups_train.json)", config_source="selection.json + rstar.json")
    (out / "lock.json").write_text(json.dumps(lock, indent=1))
    (out / "history.json").write_text(json.dumps(hist, indent=1))

    # ---- single test evaluation ----
    ds_test = T.CustomDataset(a.test_dir, class_names, eval_tf)
    tel = DataLoader(ds_test, shuffle=False, **{**kw, "num_workers": 4})
    _, preds, y, probs = T.test_epoch(model, tel, crit, dev)
    assert len(y) == 325
    acc = accuracy_score(y, preds)
    cm = confusion_matrix(y, preds, labels=range(4))
    rep = classification_report(y, preds, target_names=class_names, output_dict=True, zero_division=0)
    yb = label_binarize(y, classes=range(4))
    aucs = {class_names[c]: float(auc(*roc_curve(yb[:, c], probs[:, c])[:2])) for c in range(4)}
    with open(out / "test_predictions.csv", "w") as f:
        f.write("file,true,pred,p_" + ",p_".join(class_names) + "\n")
        for p, t, q, pr in zip(ds_test.images, y, preds, probs):
            f.write(f'"{os.path.relpath(p, a.test_dir)}",{t},{q},' + ",".join(f"{v:.6f}" for v in pr) + "\n")
    np.save(out / "test_probs.npy", probs)
    res = dict(model=a.model, seed=a.seed, test_acc=acc, n_correct=int((preds == y).sum()), n=len(y),
               mcc=float(matthews_corrcoef(y, preds)), confusion=cm.tolist(), auc=aucs, report=rep,
               train_seconds=round(time.time() - t0, 1))
    (out / "test_result.json").write_text(json.dumps(res, indent=1))

    # confusion matrix and ROC in the style of the thesis figures
    fig, ax = plt.subplots(figsize=(7, 6)); im = ax.imshow(cm, cmap="Blues")
    for i in range(4):
        for j in range(4): ax.text(j, i, cm[i, j], ha="center", va="center", color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax.set_xticks(range(4)); ax.set_yticks(range(4))
    ax.set_xticklabels(class_names, rotation=90); ax.set_yticklabels(class_names)
    ax.set_title("Confusion Matrix - TEST SET"); fig.colorbar(im); fig.tight_layout()
    fig.savefig(out / "confusion_matrix.png", dpi=130); plt.close(fig)
    fig, ax = plt.subplots(figsize=(7, 6))
    for c in range(4):
        fpr, tpr, _ = roc_curve(yb[:, c], probs[:, c]); ax.plot(fpr, tpr, label=f"{class_names[c]} (AUC={aucs[class_names[c]]:.3f})")
    ax.plot([0, 1], [0, 1], "k--"); ax.set_xlabel("False Positive Rate"); ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curves - TEST SET"); ax.legend(loc="lower right"); fig.tight_layout()
    fig.savefig(out / "roc_curves.png", dpi=130); plt.close(fig)

    # ---- Grad-CAM for every test image (predicted class) ----
    cams = gradcam_all(model, a.model, DataLoader(ds_test, shuffle=False, batch_size=16, num_workers=4), dev)
    np.savez_compressed(out / "gradcam_test.npz", cams=cams.astype(np.float16), y=y, pred=preds)
    if a.seed == 42:
        cam_grid(out / "gradcam_grid.png", a.model, ds_test, cams, probs, y, class_names)
    print(f"DONE {a.model} seed {a.seed}: test acc {acc:.4f} ({(preds == y).sum()}/325) "
          f"best ep {best_ep} val {best[0]:.4f} in {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
