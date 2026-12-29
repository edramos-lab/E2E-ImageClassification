"""B19. The exchange of backgrounds of b5, without the scale bars.

In b5 the leukocytes of an image are pasted on the leukocyte-free background of another image, and the scale bar of that image comes with its background, in its corner and
sometimes also as a mirrored copy in the areas that were filled. The type of the bar follows the class (b14) and one model uses it (b15), so an answer that follows the
background could come from the bar. Here the backgrounds are filled again from scratch: the leukocytes (10 px margin) and the corner that contains every bar (rows 191-223,
columns 189-223 of 224) are replaced by texture of the same image taken from outside both, as in the versions nc_nobar of b15, so neither a bar nor a copy of one can remain.
No pixel of that corner is taken from the image that gives the leukocytes. Images, masks, and donors are those of b5.
    exch_same / exch_other   leukocytes on the background, without bar, of an image of the same / of another class (the 3 donors of b5)
Gates: the predictions on the unchanged images match the archived ones, and the class of every donor matches the one stored by b5. Nothing is trained or selected.

Usage: python b19_exchange_without_bar.py --x224 x224.npy --index image_index.csv --runs <runs> --ckpt <folder> --b5 <results of b5> --out <dir> --models ... [--montage file.png]
"""
import argparse, contextlib, json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cv2, numpy as np, pandas as pd, timm, torch
from cellmask import cell_mask

ap = argparse.ArgumentParser()
for x in ('x224', 'index', 'runs', 'ckpt', 'b5', 'out'): ap.add_argument('--' + x, required=True)
ap.add_argument('--models', nargs='*', default=[]); ap.add_argument('--montage'); a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
_ac = torch.autocast; torch.autocast = lambda device_type, *p, **k: contextlib.nullcontext() if device_type == 'mps' else _ac(device_type, *p, **k)      # torch 2.4 has no autocast on mps; timm's EfficientViT only switches it off
dev = 'mps' if torch.backends.mps.is_available() else 'cpu'
ref0 = pd.read_csv(f'{a.runs}/efficientvit_b0/seed42/test_predictions.csv'); files, y = ref0.file.tolist(), ref0.true.to_numpy(); n = len(y)
pos = {f: i for i, f in enumerate(pd.read_csv(a.index).file)}; X = np.load(a.x224, mmap_mode='r')[[pos[f] for f in files]]
M4, M10 = (np.stack([cell_mask(x, d) for x in X]).astype(bool) for d in (4, 10))


def fill(x, m, rng):                                    # as in b5: the random numbers must be drawn in the same order to obtain the same donors
    out, todo = x.copy(), m.copy(); T = [lambda v: v[:, ::-1], lambda v: v[::-1], lambda v: v[::-1, ::-1], lambda v: v.swapaxes(0, 1), lambda v: v.swapaxes(0, 1)[:, ::-1]]
    T += [(lambda v, d=tuple(rng.integers(30, 194, 2)): np.roll(v, d, (0, 1))) for _ in range(40)]
    for t in T:
        if not todo.any(): break
        k = todo & ~t(m); out[k] = t(x)[k]; todo &= ~k
    if todo.any(): b = x[~m]; out[todo] = b[rng.integers(0, len(b), int(todo.sum()))] if len(b) else 235
    edge = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_GRADIENT, np.ones((5, 5), np.uint8)).astype(bool); s = cv2.GaussianBlur(out, (5, 5), 0); out[edge] = s[edge]; return out


def patch(x, m, bad, rng):                              # as in b15
    out, todo = x.copy(), m.copy(); T = [lambda v: v[:, ::-1], lambda v: v[::-1], lambda v: v[::-1, ::-1], lambda v: v.swapaxes(0, 1), lambda v: v.swapaxes(0, 1)[:, ::-1]] + [(lambda v, d=tuple(rng.integers(30, 194, 2)): np.roll(v, d, (0, 1))) for _ in range(60)]
    for t in T:
        if not todo.any(): break
        k = todo & ~t(bad); out[k] = t(x)[k]; todo &= ~k
    if todo.any(): b = x[~bad]; out[todo] = b[rng.integers(0, len(b), int(todo.sum()))] if len(b) else 235
    edge = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_GRADIENT, np.ones((5, 5), np.uint8)).astype(bool); s = cv2.GaussianBlur(out, (5, 5), 0); out[edge] = s[edge]; return out


rng = np.random.default_rng(0); _ = [fill(x, m, rng) for x, m in zip(X, M4)]; F10 = np.stack([fill(x, m, rng) for x, m in zip(X, M10)])
donor = lambda same: np.stack([[rng.choice([j for j in np.where((y == y[i]) if same else (y != y[i]))[0] if j != i]) for i in range(n)] for _ in range(3)])
ds, do = donor(True), donor(False); RC = np.zeros((224, 224), bool); RC[191:, 189:] = True; r2 = np.random.default_rng(19)
B = np.stack([patch(x, m | RC, m | RC, r2) for x, m in zip(X, M10)]); K = M4 & ~RC                                                                 # backgrounds without bar, filled from scratch; leukocytes outside the corner
print(f'{n} images; corner {100 * RC.mean():.1f}% of the area; leukocyte pixels lost in the corner {100 * (M4 & RC).sum() / M4.sum():.1f}%; {dev}', flush=True)


def swap(d): return np.where(K[..., None], X, B[d]).astype(np.uint8)


if a.montage:
    old = lambda d: np.where(M4[..., None], X, F10[d]).astype(np.uint8); pick = [i for c in range(4) for i in np.where(y == c)[0][[3, 11]]]
    cv2.imwrite(a.montage, cv2.cvtColor(np.concatenate([np.concatenate([X[i], X[do[0][i]], old(do[0])[i], swap(do[0])[i], swap(ds[0])[i]], 1) for i in pick]), cv2.COLOR_RGB2BGR))
C = {'full': (1, lambda k: X, None), 'exch_same': (3, lambda k: swap(ds[k]), ds), 'exch_other': (3, lambda k: swap(do[k]), do)}


@torch.no_grad()
def predict(net, u): return np.concatenate([net(torch.from_numpy(np.ascontiguousarray(u[i:i + 32])).permute(0, 3, 1, 2).float().div(255).to(dev)).argmax(1).cpu().numpy() for i in range(0, n, 32)])


for name in a.models:
    t0 = time.time(); net = timm.create_model(name, pretrained=False, num_classes=4); net.load_state_dict(torch.load(f'{a.ckpt}/{name}/seed42/best.pt', map_location='cpu', weights_only=True)); net.eval().to(dev)
    ref = pd.read_csv(f'{a.runs}/{name}/seed42/test_predictions.csv'); assert ref.file.tolist() == files; rows = []; old = pd.read_csv(f'{a.b5}/fill_predictions_{name}.csv')
    for c, (draws, make, d) in C.items():
        for k in range(draws):
            if d is not None: o = old[(old.condition == c.replace('exch', 'swapf')) & (old.draw == k)]; assert o.file.tolist() == files and (o.donor_class.to_numpy() == y[d[k]]).all(), (name, c, k, 'other donors than in b5')
            q = predict(net, make(k)); rows += [dict(model=name, condition=c, draw=k, file=files[i], true=int(y[i]), pred=int(q[i]), donor=files[d[k][i]] if d is not None else '', donor_class=int(y[d[k][i]]) if d is not None else -1) for i in range(n)]
            if c == 'full': gate = int((q == ref.pred).sum()); assert gate == n, (name, 'gate', gate)
    R = pd.DataFrame(rows); R.to_csv(f'{a.out}/exchange_predictions_{name}.csv', index=False); stat = lambda D, c, col: round(100 * float((D[D.condition == c].pred == D[D.condition == c][col]).mean()), 1)
    s = dict(model=name, gate=gate, same=stat(R, 'exch_same', 'true'), other=stat(R, 'exch_other', 'true'), other_follows_donor=stat(R, 'exch_other', 'donor_class'),
             with_bars=dict(same=stat(old, 'swapf_same', 'true'), other=stat(old, 'swapf_other', 'true'), other_follows_donor=stat(old, 'swapf_other', 'donor_class')), seconds=round(time.time() - t0, 1))
    json.dump(s, open(f'{a.out}/exchange_{name}.json', 'w'), indent=1); print(json.dumps(s), flush=True); del net
