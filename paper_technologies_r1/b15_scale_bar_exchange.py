"""B15. What do the locked models use outside the leukocytes: the burned-in scale bar, the colour, or the structure of the background?

The type of the scale bar follows the class (b14).

Corner = the rectangle that contains every bar (rows 191-223, columns 189-223 of 224; 2.3% of the area).
    full        unchanged (gate)
    nobar       corner replaced by background texture of the same image (as in b5; no leukocytes and no bar in the source pixels)
    ctrl        rectangle of the same size in the lower LEFT corner replaced in the same way; the bar stays
    bar_<type>  nobar, then the bar of that type drawn on every image (opacity and colour estimated from all images of the type: opacity = 1 - SD of the pixel over images / SD of the background)
    nc_*        the same conditions on images without leukocytes (10 px margin), filled from scratch so that no copy of a bar can remain (nc_bar keeps the original bar)
Four more versions start from nc_nobar, so that neither the leukocytes nor the bar play a part:
    nc_gray     grey levels: no colour
    nc_tint     CIELAB mean and SD of every channel matched to those of the nc_nobar image of ANOTHER class: wrong colour
    nc_shuffle  squares of 16 x 16 pixels in random order: same colours and fine texture, no red-cell shape or arrangement larger than a square
    nc_blur     Gaussian blur, sigma 8 pixels: only colour and slow changes of brightness
Gate: the predictions on the unchanged images must match the archived test_predictions.csv. Nothing is trained or selected.

Usage: as b5_background_without_outlines.py, plus --bars scale_bar_types.csv
"""
import argparse, contextlib, json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cv2, numpy as np, pandas as pd, timm, torch
from cellmask import cell_mask

ap = argparse.ArgumentParser()
for x in ('x224', 'index', 'runs', 'ckpt', 'out'): ap.add_argument('--' + x, required=True)
ap.add_argument('--models', nargs='*', default=[]); ap.add_argument('--montage'); ap.add_argument('--bars', required=True); a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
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


def patch(x, m, bad, rng):
    """area m of x replaced by pixels of transformed copies of x that lie outside `bad` (which includes m); edges are smoothed as in fill()"""
    out, todo = x.copy(), m.copy(); T = [lambda v: v[:, ::-1], lambda v: v[::-1], lambda v: v[::-1, ::-1], lambda v: v.swapaxes(0, 1), lambda v: v.swapaxes(0, 1)[:, ::-1]] + [(lambda v, d=tuple(rng.integers(30, 194, 2)): np.roll(v, d, (0, 1))) for _ in range(60)]
    for t in T:
        if not todo.any(): break
        k = todo & ~t(bad); out[k] = t(x)[k]; todo &= ~k
    if todo.any(): b = x[~bad]; out[todo] = b[rng.integers(0, len(b), int(todo.sum()))] if len(b) else 235
    edge = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_GRADIENT, np.ones((5, 5), np.uint8)).astype(bool); s = cv2.GaussianBlur(out, (5, 5), 0); out[edge] = s[edge]; return out


rng = np.random.default_rng(1); RC, LC = np.zeros((224, 224), bool), np.zeros((224, 224), bool); RC[191:, 189:] = True; LC[191:, :35] = True
sets = {'nobar': np.stack([patch(x, RC, RC | m, rng) for x, m in zip(X, M10)]), 'ctrl': np.stack([patch(x, LC, LC | RC | m, rng) for x, m in zip(X, M10)]),
        'nc_bar': np.stack([patch(x, m & ~RC, m | RC, rng) for x, m in zip(X, M10)]), 'nc_nobar': np.stack([patch(x, m | RC, m | RC, rng) for x, m in zip(X, M10)]), 'nc_ctrl': np.stack([patch(x, (m & ~RC) | LC, m | LC | RC, rng) for x, m in zip(X, M10)])}
B = pd.read_csv(a.bars); A = np.load(a.x224, mmap_mode='r'); K = {}
for t in ('black100', 'red100', 'black200'):
    v = np.stack([A[i][185:, 185:] for i in np.where(B.bar == t)[0]]).astype(np.float32); mu, sd = v.mean(0), v.std(0).mean(-1); bg_mu, bg_sd = mu[:5].mean((0, 1)), sd[:5].mean(); al = np.clip(1 - sd / bg_sd, 0, 1); al[al < .25] = 0      # rows 185-189 lie above every bar
    K[t] = (al[..., None], np.where(al[..., None] > 0, mu - (1 - al[..., None]) * bg_mu, 0)); print(f'{t}: {len(v)} images; pixels with opacity > 0.9: {int((al > .9).sum())}, partly drawn: {int(((al > 0) & (al <= .9)).sum())}, rows {185 + np.where(al.max(1) > 0)[0].min()}-{185 + np.where(al.max(1) > 0)[0].max()}, columns {185 + np.where(al.max(0) > 0)[0].min()}-{185 + np.where(al.max(0) > 0)[0].max()}')


def draw(U, t): V = U.copy(); al, c = K[t]; V[:, 185:, 185:] = np.clip(U[:, 185:, 185:] * (1 - al) + c, 0, 255).round().astype(np.uint8); return V


for t in K: sets['bar_' + t] = draw(sets['nobar'], t); sets['nc_' + t] = draw(sets['nc_nobar'], t)
def tint(x, z):
    P, D = (cv2.cvtColor(v.astype(np.float32) / 255, cv2.COLOR_RGB2LAB) for v in (x, z)); mp, sp, md, sd = P.mean((0, 1)), P.std((0, 1)) + 1e-3, D.mean((0, 1)), D.std((0, 1)) + 1e-3
    return np.clip(cv2.cvtColor(((P - mp) / sp * sd + md).astype(np.float32), cv2.COLOR_LAB2RGB) * 255, 0, 255).round().astype(np.uint8)


def shuffle(x, r): b = x.reshape(14, 16, 14, 16, 3).swapaxes(1, 2).reshape(196, 16, 16, 3)[r.permutation(196)]; return b.reshape(14, 14, 16, 16, 3).swapaxes(1, 2).reshape(224, 224, 3)


N0 = sets['nc_nobar']; don = np.array([rng.choice(np.where(y != y[i])[0]) for i in range(n)]); sets['nc_gray'] = np.stack([cv2.cvtColor(cv2.cvtColor(x, cv2.COLOR_RGB2GRAY), cv2.COLOR_GRAY2RGB) for x in N0]); sets['nc_tint'] = np.stack([tint(N0[i], N0[don[i]]) for i in range(n)])
sets['nc_shuffle'] = np.stack([shuffle(x, np.random.default_rng(i)) for i, x in enumerate(N0)]); sets['nc_blur'] = np.stack([cv2.GaussianBlur(x, (0, 0), 8) for x in N0])
own = B.set_index('file').bar.reindex(files).to_numpy(); print(f"{n} images; bars in the test set {pd.Series(own).value_counts().to_dict()}; corner {100 * RC.mean():.1f}% of the area; {dev}", flush=True)
if a.montage:
    pick = [np.where((y == c) & (own == t))[0][2] for c, t in ((0, 'black200'), (1, 'red100'), (2, 'black100'), (3, 'red100'))]; O = ['nobar', 'bar_black100', 'bar_red100', 'bar_black200', 'nc_nobar', 'nc_gray', 'nc_tint', 'nc_shuffle', 'nc_blur']
    cv2.imwrite(a.montage, cv2.cvtColor(np.concatenate([np.concatenate([X[i]] + [sets[o][i] for o in O], 1) for i in pick]), cv2.COLOR_RGB2BGR))
C = {'full': (1, lambda k: X, None), **{o: (1, lambda k, o=o: sets[o], None) for o in sets}}


@torch.no_grad()
def predict(net, u): return np.concatenate([net(torch.from_numpy(np.ascontiguousarray(u[i:i + 32])).permute(0, 3, 1, 2).float().div(255).to(dev)).argmax(1).cpu().numpy() for i in range(0, n, 32)])


for name in a.models:
    t0 = time.time(); net = timm.create_model(name, pretrained=False, num_classes=4); net.load_state_dict(torch.load(f'{a.ckpt}/{name}/seed42/best.pt', map_location='cpu', weights_only=True)); net.eval().to(dev)
    ref = pd.read_csv(f'{a.runs}/{name}/seed42/test_predictions.csv'); assert ref.file.tolist() == files; rows = []
    for c, (draws, make, d) in C.items():
        for k in range(draws):
            q = predict(net, make(k)); rows += [dict(model=name, condition=c, draw=k, file=files[i], true=int(y[i]), pred=int(q[i]), donor_class=int(y[d[k][i]]) if d is not None else -1) for i in range(n)]
            if c == 'full': gate = int((q == ref.pred).sum()); assert gate == n, (name, 'gate', gate)
    R = pd.DataFrame(rows); R.to_csv(f'{a.out}/bar_predictions_{name}.csv', index=False); P = {c: d.pred.to_numpy() for c, d in R.groupby('condition')}; share = lambda c: [round(100 * float((P[c] == k).mean()), 1) for k in range(4)]
    s = dict(model=name, gate=gate, accuracy={c: round(100 * float((P[c] == y).mean()), 1) for c in C}, changed={'nobar': int((P['nobar'] != P['full']).sum()), 'ctrl': int((P['ctrl'] != P['full']).sum()), 'nc_nobar': int((P['nc_nobar'] != P['nc_bar']).sum()), 'nc_ctrl': int((P['nc_ctrl'] != P['nc_bar']).sum())},
             recall={c: [round(100 * float((P[c][y == k] == k).mean()), 1) for k in range(4)] for c in ('nc_bar', 'nc_nobar', 'nc_gray', 'nc_shuffle', 'nc_blur')}, tint_follows_donor=round(100 * float((P['nc_tint'] == y[don]).mean()), 1), predicted_class_share={c: share(c) for c in C if '_black' in c or '_red' in c}, seconds=round(time.time() - t0, 1))
    json.dump(s, open(f'{a.out}/bar_{name}.json', 'w'), indent=1); print(json.dumps(s), flush=True); del net
