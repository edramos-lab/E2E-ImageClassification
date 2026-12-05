"""Aggregate the 3-seed locked retrain: accuracy (mean/SD, Wilson CI), per-class table, McNemar (exact, Holm),
calibration (ECE, Brier, reliability diagram). Usage: aggregate.py <runs_dir> <out_dir>"""
import json, sys, itertools
from pathlib import Path
import numpy as np, pandas as pd
from math import comb
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

runs, out = Path(sys.argv[1]), Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True)
NAMES = {"efficientnet_b0": "EfficientNet-B0", "efficientvit_b0": "EfficientViT-B0", "xception41": "Xception41",
         "convnextv2_tiny": "ConvNeXt V2-Tiny", "swin_tiny_patch4_window7_224": "Swin-Tiny",
         "inception_v4": "Inception-v4", "nextvit_base": "NextViT-Base", "deit3_base_patch16_224": "DeiT-III-Base/16"}
CLASSES = ["Benign", "[Malignant] Pre-B", "[Malignant] Pro-B", "[Malignant] early Pre-B"]


def wilson(k, n, z=1.959964):
    p = k / n; d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d; h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def ece(probs, y, bins=15):
    conf, pred = probs.max(1), probs.argmax(1); ok = (pred == y).astype(float)
    edges = np.linspace(0, 1, bins + 1); e = 0.0; rows = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            e += m.mean() * abs(ok[m].mean() - conf[m].mean()); rows.append((conf[m].mean(), ok[m].mean(), int(m.sum())))
    return e, rows


R = {}
for m in NAMES:
    for sd in sorted((runs / m).glob("seed*")):
        f = sd / "test_result.json"
        if f.exists():
            r = json.loads(f.read_text()); r["pred"] = pd.read_csv(sd / "test_predictions.csv")
            r["lock"] = json.loads((sd / "lock.json").read_text()); R[(m, r["seed"])] = r
seeds = sorted({s for _, s in R})
print("runs:", len(R), "seeds:", seeds)

# ---- accuracy over seeds ----
rows = []
for m in NAMES:
    a = {s: R[(m, s)]["test_acc"] * 100 for s in seeds if (m, s) in R}
    k = R[(m, 42)]["n_correct"]; lo, hi = wilson(k, 325)
    rows.append(dict(model=NAMES[m], key=m, **{f"acc_seed{s}": v for s, v in a.items()},
                     mean=np.mean(list(a.values())), sd=np.std(list(a.values()), ddof=1) if len(a) > 1 else np.nan,
                     seed42_correct=k, seed42_acc=k / 325 * 100, ci_lo=lo * 100, ci_hi=hi * 100,
                     best_epoch42=R[(m, 42)]["lock"]["best_epoch"], val42=R[(m, 42)]["lock"]["best_val_acc"] * 100,
                     n_train=R[(m, 42)]["lock"]["n_train"], n_val=R[(m, 42)]["lock"]["n_val"]))
acc = pd.DataFrame(rows); acc.to_csv(out / "accuracy_by_seed.csv", index=False)

# ---- per-class (seed 42) ----
pc = []
for m in NAMES:
    cm = np.array(R[(m, 42)]["confusion"]); p = np.diag(cm) / np.maximum(cm.sum(0), 1); r = np.diag(cm) / cm.sum(1)
    f = 2 * p * r / np.maximum(p + r, 1e-12)
    pc.append(dict(model=NAMES[m], errors=int(325 - np.trace(cm)), B_to_eP=int(cm[0, 3]), benign_recall=r[0] * 100,
                   eP_precision=p[3] * 100, macro_f1=f.mean() * 100, mcc=R[(m, 42)]["mcc"],
                   cm=json.dumps(cm.tolist())))
pd.DataFrame(pc).to_csv(out / "per_class_seed42.csv", index=False)

# ---- McNemar (exact two-sided, Holm) on seed-42 locked models ----
corr = {m: (R[(m, 42)]["pred"].true == R[(m, 42)]["pred"].pred).to_numpy() for m in NAMES}
files = R[(next(iter(NAMES)), 42)]["pred"].file
for m in NAMES: assert (R[(m, 42)]["pred"].file == files).all()
pairs = []
for a_, b_ in itertools.combinations(NAMES, 2):
    n01 = int((corr[a_] & ~corr[b_]).sum()); n10 = int((~corr[a_] & corr[b_]).sum())
    p = 1.0 if n01 + n10 == 0 else min(1.0, 2 * sum(comb(n01 + n10, i) for i in range(0, min(n01, n10) + 1)) / 2 ** (n01 + n10))
    pairs.append(dict(a=NAMES[a_], b=NAMES[b_], a_only=n01, b_only=n10, p=p))
mc = pd.DataFrame(pairs).sort_values("p").reset_index(drop=True)
mc["p_holm"] = np.minimum(1.0, np.maximum.accumulate((len(mc) - np.arange(len(mc))) * mc.p))
mc["significant"] = mc.p_holm < 0.05
mc.to_csv(out / "mcnemar_seed42.csv", index=False)

# ---- calibration (seed 42) ----
cal = []; fig, axs = plt.subplots(2, 4, figsize=(15, 7.5), sharex=True, sharey=True)
for ax, m in zip(axs.ravel(), NAMES):
    pr = R[(m, 42)]["pred"]; P = pr[[c for c in pr.columns if c.startswith("p_")]].to_numpy(); y = pr.true.to_numpy()
    e, bins = ece(P, y); brier = float(((P - np.eye(4)[y]) ** 2).sum(1).mean()); nll = float(-np.log(np.maximum(P[np.arange(len(y)), y], 1e-12)).mean())
    cal.append(dict(model=NAMES[m], ece=e, brier=brier, nll=nll, mean_conf=float(P.max(1).mean())))
    ax.plot([0, 1], [0, 1], "k--", lw=1)
    ax.scatter([b[0] for b in bins], [b[1] for b in bins], s=[8 + 3 * b[2] ** 0.5 * 3 for b in bins], alpha=.8)
    ax.set_title(f"{NAMES[m]}  ECE={e:.3f}", fontsize=10); ax.grid(alpha=.3)
for ax in axs[1]: ax.set_xlabel("Mean confidence")
for ax in axs[:, 0]: ax.set_ylabel("Accuracy")
fig.tight_layout(); fig.savefig(out / "reliability_seed42.png", dpi=150); plt.close(fig)
pd.DataFrame(cal).to_csv(out / "calibration_seed42.csv", index=False)

# ---- test-accuracy figure: seed-42 locked model with Wilson CI, and seed spread ----
o = acc.sort_values("seed42_acc"); fig, ax = plt.subplots(figsize=(8, 4.6)); y = np.arange(len(o))
ax.errorbar(o.seed42_acc, y, xerr=[o.seed42_acc - o.ci_lo, o.ci_hi - o.seed42_acc], fmt="o", capsize=3, label="Locked model (seed 42), 95% Wilson CI")
for yy, (_, r) in zip(y, o.iterrows()):
    vals = [r[f"acc_seed{s}"] for s in seeds if f"acc_seed{s}" in r and not np.isnan(r[f"acc_seed{s}"])]
    ax.scatter(vals, [yy] * len(vals), marker="x", color="C3", s=28, zorder=5, label="Individual seeds" if yy == 0 else None)
ax.set_yticks(y); ax.set_yticklabels(o.model); ax.set_xlabel("Test accuracy (%), n = 325"); ax.grid(alpha=.3); ax.legend(loc="upper left", fontsize=8)
fig.tight_layout(); fig.savefig(out / "figure_test_wilson.pdf"); plt.close(fig)

pd.set_option("display.width", 220); pd.set_option("display.max_columns", 30)
print(acc[["model", *[f"acc_seed{s}" for s in seeds], "mean", "sd", "seed42_acc", "ci_lo", "ci_hi", "best_epoch42", "val42"]].round(2).to_string(index=False))
print(pd.DataFrame(pc).drop(columns="cm").round(2).to_string(index=False))
print(pd.DataFrame(cal).round(4).to_string(index=False))
print(mc.round(4).head(10).to_string(index=False)); print("significant pairs:", int(mc.significant.sum()), "of", len(mc))
