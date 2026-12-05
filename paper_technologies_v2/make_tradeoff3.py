"""Accuracy (3-seed mean +/- SD) vs TensorRT FP16 latency on the Jetson Orin Nano -> PDF.
usage: make_tradeoff2.py <locked8_table.csv> <accuracy_by_seed.csv> <out.pdf>; DeiT-III uses the re-exported engine deit_u17."""
import sys, csv, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
T = {(r["model"], r["prec"]): r for r in csv.DictReader(open(sys.argv[1]))}
A = {r["key"]: r for r in csv.DictReader(open(sys.argv[2]))}
NAME = {"efficientvit_b0": "EfficientViT-B0", "efficientnet_b0": "EfficientNet-B0", "xception41": "Xception41", "swin_tiny_patch4_window7_224": "Swin-Tiny",
        "inception_v4": "Inception-v4", "nextvit_base": "NextViT-Base", "deit3_base_patch16_224": "DeiT-III-Base/16", "convnextv2_tiny": "ConvNeXt V2-Tiny"}
PAR = {"efficientvit_b0": 2.134, "efficientnet_b0": 4.013, "xception41": 24.929, "swin_tiny_patch4_window7_224": 27.522, "inception_v4": 41.149, "nextvit_base": 43.798, "deit3_base_patch16_224": 85.819, "convnextv2_tiny": 27.870}  # four-class heads
fig, ax = plt.subplots(figsize=(7.6, 4.8))
for k, n in NAME.items():
    lat = float(T[("deit_u17" if k == "deit3_base_patch16_224" else k, "fp16")]["mean_ms"]); mu = float(A[k]["mean"]); sd = float(A[k]["sd"])
    ax.errorbar(lat, mu, yerr=sd, fmt="none", capsize=3, color="gray", lw=1, zorder=1)
    ax.scatter(lat, mu, s=30 + PAR[k] * 6, color="C0", alpha=.8, zorder=2)
    ax.annotate(n, (lat, mu), textcoords="offset points", xytext=(9, 6 if k not in ("swin_tiny_patch4_window7_224", "xception41") else -12), fontsize=8)
ax.set_xlabel("TensorRT FP16 latency on Jetson Orin Nano (ms per image, batch size 1)"); ax.set_ylabel("Test accuracy, mean ± SD over 3 seeds (%)")
ax.set_ylim(78, 101); ax.set_xlim(0, 7.5); ax.grid(alpha=.3); fig.tight_layout(); fig.savefig(sys.argv[3])
