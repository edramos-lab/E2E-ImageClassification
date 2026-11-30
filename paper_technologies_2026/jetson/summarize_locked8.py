"""Merge results_raw.jsonl (+ baselines.jsonl) and tegrastats logs of the locked-model Jetson run into one table.
Power = mean VDD_IN over the 1 s tegrastats samples with GR3D_FREQ > 50 % (the benchmark phase: warm-up, timed run,
sustained run); idle = mean VDD_IN of the 30 s idle log taken before the run with the same containers running.
usage: summarize_locked8.py <out_dir> <table.csv>"""
import json, re, os, sys, collections, numpy as np
out, dest = sys.argv[1], sys.argv[2]
R = collections.defaultdict(dict)
for fn in ("results_raw.jsonl", "baselines.jsonl"):
    p = os.path.join(out, fn)
    if not os.path.exists(p): continue
    for l in open(p):
        try: d = json.loads(l)
        except Exception: continue
        R[(d["model"], d["prec"])].update({k: v for k, v in d.items() if k not in ("model", "prec")})
def tegra(f, busy=True):
    pw, tj = [], []
    if not os.path.exists(f): return None, None, 0
    for l in open(f):
        a = re.search(r"VDD_IN (\d+)mW", l); b = re.search(r"tj@([\d.]+)C", l); g = re.search(r"GR3D_FREQ (\d+)%", l)
        if a and g and (not busy or int(g.group(1)) > 50): pw.append(int(a.group(1))); tj.append(float(b.group(1)) if b else np.nan)
    return (float(np.mean(pw)) / 1000, float(np.nanmax(tj)), len(pw)) if pw else (None, None, 0)
idle, idle_tj, _ = tegra(os.path.join(out, "tegrastats_idle.log"), busy=False)
order = ["efficientvit_b0", "efficientnet_b0", "xception41", "swin_tiny_patch4_window7_224", "inception_v4", "nextvit_base", "deit3_base_patch16_224", "convnextv2_tiny", "deit_u17b", "deit_u17c"]
rows = ["model,prec,correct,agree_pt_fp32,mean_ms,std_ms,p99_ms,fps,sustained_fps,plan_mb,power_W,n_power_samples,max_Tj_C,energy_mJ_per_img,energy_over_idle_mJ_per_img,idle_W"]
for m in order:
    for p in ("torch_fp32", "ort_fp32", "fp32", "fp16", "int8"):
        d = R.get((m, p))
        if not d: continue
        pw, tj, n = tegra(os.path.join(out, f"tegrastats_{m}_{p}.log"))
        fps = d.get("sustained_fps") or d.get("fps")
        e = round(pw * 1000 / fps, 2) if pw and fps else None
        e2 = round((pw - idle) * 1000 / fps, 2) if pw and fps else None
        rows.append(",".join(str(x) for x in [m, p, d.get("correct"), d.get("agree_pt_fp32"), d.get("mean_ms"), d.get("std_ms"), d.get("p99_ms"), d.get("fps"), d.get("sustained_fps"), d.get("plan_mb"), round(pw, 2) if pw else None, n, round(tj, 1) if tj else None, e, e2, round(idle, 2)]))
open(dest, "w").write("\n".join(rows) + "\n"); print("\n".join(rows))
