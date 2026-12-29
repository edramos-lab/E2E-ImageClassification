"""B16. Control for b5 and b15: do the faint outlines left by the removal of the leukocytes tell the class?

Every test image without leukocytes and scale bar (nc_nobar of b15, same masks and same filling) is edited once more: the area that the leukocytes of a DONOR image occupy is replaced as well.
    own      nothing added (nc_nobar, filled with another random draw)
    same     + the area of an image of the same class
    other    + the area of an image of another class
The leukocyte area depends on the class (b18), so for every test image the two donors are drawn as a pair that leaves the same area replaced (difference below 1% of the image). Without this, `other` would also remove
more or less background than `same`. If the outlines carried the class, the answers on `other` would lose accuracy against `same` and follow the class of the donor.
Four pairs per image; intervals from 10,000 bootstrap draws of the identity groups of the test images. Predictions are saved.

Usage: python b16_outline_control.py <b15 script> --models ... --groups <test_identity_groups.json: file -> group> --out <dir> -- <arguments of b15 without --models>
"""
import argparse, json, os, runpy, sys, time
import numpy as np, pandas as pd, timm, torch

i = sys.argv.index('--'); src = sys.argv[1]; ap = argparse.ArgumentParser(); ap.add_argument('--models', nargs='+'); ap.add_argument('--groups'); ap.add_argument('--out'); a = ap.parse_args(sys.argv[2:i]); sys.argv = [src] + sys.argv[i + 1:]
g = runpy.run_path(src, run_name='outline'); X, y, M10, RC, patch, files, dev, predict, args = (g[k] for k in ('X', 'y', 'M10', 'RC', 'patch', 'files', 'dev', 'predict', 'a')); n = len(y); rng = np.random.default_rng(16); D = 4
F = (M10 | RC).reshape(n, -1).astype(np.float32); s0 = F.sum(1); U = (s0[:, None] + s0[None] - F @ F.T) / F.shape[1]        # share of the image replaced when image k also loses the area of donor j
don = np.zeros((2, D, n), int); few = 0
for k in range(n):
    A, B = np.where((y == y[k]) & (np.arange(n) != k))[0], np.where(y != y[k])[0]; I, J = np.where(np.abs(U[k, A][:, None] - U[k, B][None]) < .01); few += len(I) < 50; q = rng.choice(len(I), D, replace=len(I) < D); don[0, :, k], don[1, :, k] = A[I[q]], B[J[q]]


def make(d): m = [M10[k] | RC if d is None else M10[k] | RC | M10[d[k]] for k in range(n)]; return np.stack([patch(X[k], m[k], m[k], rng) for k in range(n)])


S = {('own', 0): make(None), **{('same', d): make(don[0, d]) for d in range(D)}, **{('other', d): make(don[1, d]) for d in range(D)}}; ar = {c: np.mean([U[np.arange(n), don[j, d]] for d in range(D)]) * 100 for j, c in enumerate(('same', 'other'))}
print(f"area replaced: own {100 * s0.mean() / F.shape[1]:.1f}%, same {ar['same']:.1f}%, other {ar['other']:.1f}%; images with fewer than 50 pairs: {few}; donors of `other` by class {np.bincount(y[don[1]].ravel(), minlength=4).tolist()}; {dev}", flush=True)
G = json.load(open(a.groups)); u, gi = np.unique([str(G[f]) for f in files], return_inverse=True); os.makedirs(a.out, exist_ok=True); print(len(u), 'groups', flush=True); r = np.random.default_rng(0).integers(0, len(u), (10000, len(u))); c = np.bincount(gi, minlength=len(u))
ci = lambda v: [round(100 * float(q), 2) for q in np.percentile(np.bincount(gi, v, len(u))[r].sum(1) / c[r].sum(1), [2.5, 97.5])]
for name in a.models:
    t0 = time.time(); net = timm.create_model(name, pretrained=False, num_classes=4); net.load_state_dict(torch.load(f'{args.ckpt}/{name}/seed42/best.pt', map_location='cpu', weights_only=True)); net.eval().to(dev)
    ref = pd.read_csv(f'{args.runs}/{name}/seed42/test_predictions.csv'); assert ref.file.tolist() == files; gate = int((predict(net, X) == ref.pred).sum()); assert gate == n, (name, 'gate', gate)
    P = {k: predict(net, v) for k, v in S.items()}; ok = {c_: np.mean([(P[k] == y) for k in P if k[0] == c_], 0) for c_ in ('own', 'same', 'other')}; d = ok['other'] - ok['same']
    fo, fs = (np.mean([P[w, e] == y[don[1, e]] for e in range(D)], 0) for w in ('other', 'same'))       # answers equal to the class of the `other` donor: with its outlines, and with those of the paired donor of the image's own class
    s = dict(model=name, gate=gate, accuracy={k: round(100 * float(v.mean()), 1) for k, v in ok.items()}, other_minus_same=round(100 * float(d.mean()), 2), interval95=ci(d), follows_donor=round(100 * float(fo.mean()), 1), follows_donor_with_same_outlines=round(100 * float(fs.mean()), 1), follows_difference=round(100 * float((fo - fs).mean()), 2), follows_interval95=ci(fo - fs), seconds=round(time.time() - t0, 1))
    pd.DataFrame([dict(file=files[k], true=int(y[k]), condition=w, pair=e, donor_class=int(y[don[('same', 'other').index(w), e, k]]) if w != 'own' else -1, pred=int(v[k])) for (w, e), v in P.items() for k in range(n)]).to_csv(f'{a.out}/outline_predictions_{name}.csv', index=False)
    json.dump(s, open(f'{a.out}/outline_{name}.json', 'w'), indent=1); print(json.dumps(s), flush=True); del net
