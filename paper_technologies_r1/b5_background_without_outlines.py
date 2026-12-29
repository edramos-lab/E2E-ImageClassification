"""B5. Stricter version of the background tests of b4_locked_model_evidence.py.

In b4 the leukocytes are replaced by one flat colour, so their outlines (number, size, position) can still be seen. Here the cell area is filled with background
texture of the same image (pixels of mirrored, rotated and shifted copies that are not cells; seams smoothed), so no outline is left.
    bgfill          cells removed (mask dilated by 4 pixels) and filled with background texture
    bgfill10        the same with a dilation of 10 pixels (about 45 pixels of the original), so no rim of cytoplasm can remain
    swapf_same/other the cells of the image on the bgfill10 background of a random image of the same / of another class (3 donors per image)
Gate: the predictions on the unchanged images must match the archived test_predictions.csv. Nothing is trained or selected.

Usage: python b5_background_without_outlines.py --x224 x224.npy --index image_index.csv --runs <runs> --ckpt <folder> --out <dir> --models ... [--montage file.png]
"""
import argparse, contextlib, json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cv2, numpy as np, pandas as pd, timm, torch
from cellmask import cell_mask

ap = argparse.ArgumentParser()
for x in ('x224', 'index', 'runs', 'ckpt', 'out'): ap.add_argument('--' + x, required=True)
ap.add_argument('--models', nargs='*', default=[]); ap.add_argument('--montage'); a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
_ac = torch.autocast; torch.autocast = lambda device_type, *p, **k: contextlib.nullcontext() if device_type == 'mps' else _ac(device_type, *p, **k)      # torch 2.4 has no autocast on mps; timm's EfficientViT only switches it off
dev = 'mps' if torch.backends.mps.is_available() else 'cpu'
ref0 = pd.read_csv(f'{a.runs}/efficientvit_b0/seed42/test_predictions.csv'); files, y = ref0.file.tolist(), ref0.true.to_numpy(); n = len(y)
pos = {f: i for i, f in enumerate(pd.read_csv(a.index).file)}; X = np.load(a.x224, mmap_mode='r')[[pos[f] for f in files]]
M4, M10 = (np.stack([cell_mask(x, d) for x in X]).astype(bool) for d in (4, 10))


def fill(x, m, rng):
    """cell area of x replaced by pixels of transformed copies of x that are not cells"""
    out, todo = x.copy(), m.copy(); T = [lambda v: v[:, ::-1], lambda v: v[::-1], lambda v: v[::-1, ::-1], lambda v: v.swapaxes(0, 1), lambda v: v.swapaxes(0, 1)[:, ::-1]]
    T += [(lambda v, d=tuple(rng.integers(30, 194, 2)): np.roll(v, d, (0, 1))) for _ in range(40)]
    for t in T:
        if not todo.any(): break
        k = todo & ~t(m); out[k] = t(x)[k]; todo &= ~k
    if todo.any(): b = x[~m]; out[todo] = b[rng.integers(0, len(b), int(todo.sum()))] if len(b) else 235
    edge = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_GRADIENT, np.ones((5, 5), np.uint8)).astype(bool); s = cv2.GaussianBlur(out, (5, 5), 0); out[edge] = s[edge]; return out, float(todo.mean())


rng = np.random.default_rng(0); F4 = [fill(x, m, rng) for x, m in zip(X, M4)]; F10 = [fill(x, m, rng) for x, m in zip(X, M10)]; left = max(f[1] for f in F4 + F10); F4, F10 = (np.stack([f[0] for f in q]) for q in (F4, F10))
donor = lambda same: np.stack([[rng.choice([j for j in np.where((y == y[i]) if same else (y != y[i]))[0] if j != i]) for i in range(n)] for _ in range(3)])
ds, do = donor(True), donor(False)
print(f'{n} images; area removed: {100 * M4.mean():.1f}% (4 px) and {100 * M10.mean():.1f}% (10 px); by class at 10 px {[round(100 * float(M10[y == c].mean()), 1) for c in range(4)]}; largest share filled with single random pixels {100 * left:.1f}%; {dev}', flush=True)


def swap(d): return np.where(M4[..., None], X, F10[d]).astype(np.uint8)


if a.montage:
    pick = [i for c in range(4) for i in np.where(y == c)[0][[3, 11]]]
    cv2.imwrite(a.montage, cv2.cvtColor(np.concatenate([np.concatenate([X[i], F4[i], F10[i], swap(ds[0])[i], swap(do[0])[i]], 1) for i in pick]), cv2.COLOR_RGB2BGR))
C = {'full': (1, lambda k: X, None), 'bgfill': (1, lambda k: F4, None), 'bgfill10': (1, lambda k: F10, None), 'swapf_same': (3, lambda k: swap(ds[k]), ds), 'swapf_other': (3, lambda k: swap(do[k]), do)}


@torch.no_grad()
def predict(net, u): return np.concatenate([net(torch.from_numpy(np.ascontiguousarray(u[i:i + 32])).permute(0, 3, 1, 2).float().div(255).to(dev)).argmax(1).cpu().numpy() for i in range(0, n, 32)])


for name in a.models:
    t0 = time.time(); net = timm.create_model(name, pretrained=False, num_classes=4); net.load_state_dict(torch.load(f'{a.ckpt}/{name}/seed42/best.pt', map_location='cpu', weights_only=True)); net.eval().to(dev)
    ref = pd.read_csv(f'{a.runs}/{name}/seed42/test_predictions.csv'); assert ref.file.tolist() == files; rows = []
    for c, (draws, make, d) in C.items():
        for k in range(draws):
            q = predict(net, make(k)); rows += [dict(model=name, condition=c, draw=k, file=files[i], true=int(y[i]), pred=int(q[i]), donor_class=int(y[d[k][i]]) if d is not None else -1) for i in range(n)]
            if c == 'full': gate = int((q == ref.pred).sum()); assert gate == n, (name, 'gate', gate)
    R = pd.DataFrame(rows); R.to_csv(f'{a.out}/fill_predictions_{name}.csv', index=False); R['ok'] = 100. * (R.pred == R.true); R['donor'] = 100. * (R.pred == R.donor_class); o = R.condition == 'swapf_other'
    s = dict(model=name, gate=gate, **R.groupby('condition').ok.mean().round(1).to_dict(), swapf_other_follows_donor=round(R[o].donor.mean(), 1), recall_bgfill10=[round(R[(R.condition == 'bgfill10') & (R.true == c)].ok.mean(), 1) for c in range(4)], seconds=round(time.time() - t0, 1))
    json.dump(s, open(f'{a.out}/fill_{name}.json', 'w'), indent=1); print(s, flush=True); del net
