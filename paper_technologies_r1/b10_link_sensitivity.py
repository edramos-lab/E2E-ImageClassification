"""B10. How small an overlap does the field-link detector of b8 still find?

For 80 images (20 per class, drawn at random) a second frame with a KNOWN overlap is built: the image is moved by a random translation so that a share s of the frame stays visible,
the rest is filled with another image of the same class that has no field link with it, and the result is changed as a second capture would be (brightness and contrast +-6%, defocus blur
sigma 0.4-1.2 px at 512 x 384, noise sd 2 grey levels, JPEG quality 80-95). Keypoints, matching, scale-bar mask, geometry filter and threshold are those of b8 and b9.

Usage: python b10_link_sensitivity.py --raw <Blood cell Cancer [ALL]> --groups groups_all.json --links field_links.csv --summary field_summary.json --out <dir>
"""
import argparse, io, json, os, time
from concurrent.futures import ThreadPoolExecutor
import cv2, numpy as np, pandas as pd
from PIL import Image

ap = argparse.ArgumentParser()
for x in ('raw', 'groups', 'links', 'summary', 'out'): ap.add_argument('--' + x, required=True)
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True); cv2.setNumThreads(1); cv2.setRNGSeed(0); rng = np.random.default_rng(0); thr = json.load(open(a.summary))['threshold']; W, H, K = 512, 384, 300
files = sorted(json.load(open(a.groups))); L = pd.read_csv(a.links); linked = {frozenset(x) for x in zip(L.a, L.b)}; cl = lambda f: f.split('/')[0]; pick = [f for c in sorted({cl(f) for f in files}) for f in rng.choice([f for f in files if cl(f) == c], 20, replace=False)]


def read(f): return f, cv2.cvtColor(cv2.resize(np.asarray(Image.open(io.BytesIO(open(f'{a.raw}/{f}', 'rb').read())).convert('RGB')), (W, H), interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2GRAY)


t0 = time.time()
with ThreadPoolExecutor(8) as ex: I = dict(ex.map(read, pick))
print(len(I), 'images read in', round(time.time() - t0), 's', flush=True)


def feats(g):
    k, d = cv2.SIFT_create(nfeatures=K).detectAndCompute(g, None); p = np.array([q.pt for q in k[:K]], np.float32).reshape(-1, 2); d = d[:K].astype(np.float32); d /= np.linalg.norm(d, axis=1, keepdims=True) + 1e-6; m = ~((p[:, 0] >= .69 * W) & (p[:, 1] >= .88 * H)); return p[m], d[m]


def link(A, B):
    S = A[1] @ B[1].T; o = np.argsort(-S, 1)[:, :2]; d = np.sqrt(np.clip(2 - 2 * np.take_along_axis(S, o, 1), 0, None)); g = d[:, 0] < .75 * d[:, 1]
    if g.sum() < 8: return 0
    P, Q = A[0][g], B[0][o[g, 0]]; M, m = cv2.estimateAffinePartial2D(P, Q, method=cv2.RANSAC, ransacReprojThreshold=4.0, maxIters=2000, confidence=.995)
    if M is None or not .95 <= np.hypot(M[0, 0], M[1, 0]) <= 1.05 or abs(np.degrees(np.arctan2(M[1, 0], M[0, 0]))) > 3: return 0
    k = m.ravel().astype(bool); return len(np.unique(np.c_[P[k].round(), Q[k].round()], axis=0))


rows = []; F = {f: feats(g) for f, g in I.items()}
for n, f in enumerate(pick):
    mate = next(g for g in pick[n - n % 20:n - n % 20 + 20][(n % 20) + 1:] + pick[n - n % 20:n] if frozenset((f, g)) not in linked)
    for s in (1.0, .75, .5, .35, .25, .15, .10, 0.0):
        if s > 0: u = rng.uniform(s, 1); fx, fy = (u, s / u) if rng.random() < .5 else (s / u, u); dx, dy = int(round(W * (1 - fx))) * rng.choice((-1, 1)), int(round(H * (1 - fy))) * rng.choice((-1, 1))
        else: dx, dy = W, 0
        g = cv2.warpAffine(I[f], np.float32([[1, 0, dx], [0, 1, dy]]), (W, H), borderMode=cv2.BORDER_CONSTANT, borderValue=0); m = cv2.warpAffine(np.ones((H, W), np.uint8), np.float32([[1, 0, dx], [0, 1, dy]]), (W, H)) > 0
        x = np.where(m, g, I[mate]).astype(np.float32); x = cv2.GaussianBlur(x, (0, 0), rng.uniform(.4, 1.2)); x = (x - x.mean()) * rng.uniform(.94, 1.06) + x.mean() * rng.uniform(.94, 1.06) + rng.normal(0, 2, x.shape); x = cv2.imdecode(cv2.imencode('.jpg', np.clip(x, 0, 255).astype(np.uint8), [cv2.IMWRITE_JPEG_QUALITY, int(rng.integers(80, 96))])[1], 0)
        i = link(F[f], feats(x)); rows.append(dict(file=f, cls=cl(f), overlap=s, inliers=i, found=i >= thr))
R = pd.DataFrame(rows); R.to_csv(f'{a.out}/link_sensitivity.csv', index=False); t = R.pivot_table(index='cls', columns='overlap', values='found'); t.loc['All'] = R.groupby('overlap').found.mean(); print(f'threshold {thr}; share of the synthetic pairs that are found (%)'); print((100 * t).round(0).to_string()); print('median inliers', R.groupby('overlap').inliers.median().to_dict())
