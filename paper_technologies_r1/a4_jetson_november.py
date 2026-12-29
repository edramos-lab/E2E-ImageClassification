"""A4. Summary of the Jetson measurements of 16-17 November 2026 (first-stage checkpoints).

These runs are a different session from the December benchmark of the locked models: other checkpoints and another idle load (4.48 W
against 6.50 W), so power is compared only inside this session. The engines were built from first-stage weights, whose training side held
299 of the 325 test images, so test accuracy is NOT reported; the agreement of each engine with its own FP32 model is.
DeiT-III-Base/16 is left out: its export was faulty in that session (23% agreement) and its FP32 and INT8 engines ran out of memory.

Usage: python a4_jetson_november.py --root <jetson_int8_eval> --out <dir>
"""
import argparse, json, os, re
import numpy as np, pandas as pd

NAME = {'efficientvit_b0': 'EfficientViT-B0', 'efficientnet_b0': 'EfficientNet-B0', 'xception41': 'Xception41', 'swin_tiny_patch4_window7_224': 'Swin-Tiny',
        'inception_v4': 'Inception-v4', 'nextvit_base': 'NextViT-Base', 'convnextv2_tiny': 'ConvNeXt V2-Tiny'}
ap = argparse.ArgumentParser(); ap.add_argument('--root', required=True); ap.add_argument('--out', required=True); a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)


def teg(path):
    P, T, G = [], [], []
    for l in open(path):
        w, t, g = re.search(r'VDD_IN (\d+)mW', l), re.search(r'tj@([\d.]+)C', l), re.search(r'GR3D_FREQ (\d+)%', l)
        if w and t and g: P.append(int(w[1]) / 1000); T.append(float(t[1])); G.append(int(g[1]))
    return np.array(P), np.array(T), np.array(G)


R = {}
for l in open(f'{a.root}/all8/out/results_raw.jsonl'):
    if l.startswith('{'):
        d = json.loads(l); R.setdefault((d['model'], d['prec']), {}).update(d)
rows = []
for m in NAME:
    for p in ('fp32', 'fp16', 'int8'):
        d = R[(m, p)]; f = f'{a.root}/all8/out/tegrastats_{m}_{p}.log'
        P, T, G = teg(f) if os.path.exists(f) else (np.array([]), np.array([]), np.array([]))
        b = G > 50; pw = P[b].mean() if b.any() else np.nan
        lay, i8 = d.get('layers'), (d.get('precision_mentions') or {}).get('Int8')
        if m == 'efficientvit_b0' and p == 'int8': lay, i8 = 135, 3                     # engine built the day before (SUMMARY.md)
        rows.append(dict(model=NAME[m], prec=p, latency_ms=d['mean_ms'], sd_ms=d['std_ms'], sustained_fps=d['sustained_fps'], agree_fp32=100 * d['agree_pt_fp32'], layers=lay, int8_layers=i8,
                         engine_MB=d.get('plan_mb'), power_W=pw, max_Tj=T[b].max() if b.any() else np.nan, energy_mJ=1000 * pw / d['sustained_fps'], n_power=int(b.sum())))
t = pd.DataFrame(rows); t.round(3).to_csv(f'{a.out}/november_int8_all.csv', index=False)
f, i = t[t.prec == 'fp16'].set_index('model'), t[t.prec == 'int8'].set_index('model')
c = pd.DataFrame({'INT8 layers': i.int8_layers.astype(int).astype(str) + '/' + i.layers.astype(int).astype(str), 'agree FP32 %': i.agree_fp32, 'FP16 ms': f.latency_ms, 'INT8 ms': i.latency_ms, 'speedup vs FP16': f.latency_ms / i.latency_ms,
                  'FP16 W': f.power_W, 'INT8 W': i.power_W, 'FP16 mJ': f.energy_mJ, 'INT8 mJ': i.energy_mJ, 'energy change %': 100 * (i.energy_mJ / f.energy_mJ - 1), 'FP16 MB': f.engine_MB, 'INT8 MB': i.engine_MB})
c.round(3).to_csv(f'{a.out}/november_int8_vs_fp16.csv'); print('INT8 (implicit entropy calibration, training images) against FP16, November session'); print(c.round(2).to_string())

print('\nContinuous operation of EfficientViT-B0 (first-stage checkpoint, MAXN_SUPER)')
rows = []
for p in ('fp16', 'int8'):
    fps = [float(x) for x in re.findall(r'\(\d+, ([\d.]+)\)', open(f'{a.root}/logs/bench_{p}.log').read())]; P, T, G = teg(f'{a.root}/logs/tegrastats_{p}.log'); b = G > 50; P, T = P[b], T[b]
    rows.append(dict(prec=p, windows_10s=len(fps), seconds_logged=len(P), fps_first=fps[0], fps_last=fps[-1], fps_min=min(fps), fps_max=max(fps), fps_drift_pct=100 * (fps[-1] / fps[0] - 1), power_first60=P[:60].mean(), power_last60=P[-60:].mean(),
                     Tj_start=T[0], Tj_last60=T[-60:].mean(), Tj_prev60=T[-120:-60].mean(), Tj_max=T.max()))
s = pd.DataFrame(rows); s.round(3).to_csv(f'{a.out}/november_sustained.csv', index=False); print(s.round(2).to_string(index=False))

q = open(f'{a.root}/qdq/bench_all.log').read(); lat = {k: [float(x) for x in re.findall(rf'{k} latency .*?mean ([\d.]+) ms', q)] for k in ('fp16', 'qdq')}
b = re.search(r"layers (\d+), .*?'Int8': (\d+)", open(f'{a.root}/qdq/build_qdq.log').read()); ag = re.search(r'agreement with FP32 ONNX ([\d.]+)', open(f'{a.root}/qdq/eval_qdq.log').read())[1]
print(f"\nExplicit Q/DQ engine of EfficientViT-B0: {b[2]} of {b[1]} layers with INT8 tensors, agreement with FP32 {100 * float(ag):.2f}%, latency {np.mean(lat['qdq']):.2f} ms against {np.mean(lat['fp16']):.2f} ms for FP16 in the same run ({np.mean(lat['qdq']) / np.mean(lat['fp16']):.2f}x)")
json.dump(dict(int8_layers=int(b[2]), layers=int(b[1]), agree=float(ag), latency=lat), open(f'{a.out}/november_qdq.json', 'w'), indent=1)
