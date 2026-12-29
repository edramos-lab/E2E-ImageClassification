"""B8. Which images of the data set show the same physical field, wholly or in part?

b2 compared the test images with the training images and found partial overlaps that file names, MD5 and pHash do not see. Here every pair of images of the same
class is compared (3,202 images after the removal of exact copies), so that overlapping fields can be grouped. Differences from b2: keypoints in the corner of the
scale bar are ignored, because its text gives up to 26 false matches between unrelated images, and the transform is saved.
A link needs a similarity transform (RANSAC, scale 0.67-1.5, reprojection error 4 px at 512 x 384) with at least `threshold` inliers. The threshold is set by pairs of
DIFFERENT classes (different diagnosis, so different patients): each test image against as many images of the other classes as it has same-class training images.

Usage: python b8_field_links.py --sift sift.npz --index image_index.csv --test test_files.txt --groups groups_all.json --out <dir> --part within|negative <k> <n>
"""
import argparse, json, os, time
import cv2, numpy as np, pandas as pd

ap = argparse.ArgumentParser()
for x in ('sift', 'index', 'test', 'groups', 'out'): ap.add_argument('--' + x, required=True)
ap.add_argument('--min_match', type=int, default=8); ap.add_argument('--part', nargs=3, required=True); a = ap.parse_args(); os.makedirs(a.out, exist_ok=True); cv2.setNumThreads(1); cv2.setRNGSeed(0)
G = json.load(open(a.groups)); T = pd.read_csv(a.index); files = T.file.to_numpy().astype(str); cls = T['class'].to_numpy(); test = {l.strip().replace('test/', '', 1) for l in open(a.test) if l.strip()}
kept = np.array([i for i, f in enumerate(files) if f in G]); assert len(kept) == 3202; Z = np.load(a.sift); assert (Z['files'].astype(str) == files).all(); kp, nk, raw = Z['kp'], Z['nk'], Z['de']
corner = (kp[..., 0] >= .69 * 512) & (kp[..., 1] >= .88 * 384); valid = (np.arange(kp.shape[1])[None] < nk[:, None]) & ~corner


def load(ix): d = raw[ix].astype(np.float32); d /= np.sqrt(np.einsum('ikd,ikd->ik', d, d))[..., None] + 1e-6; return d


def links(q, pool, chunk=128):
    """verified matches of image q in the pool: (image, inliers, shift of the centre, scale, rotation, share of the frame spanned by the inliers)"""
    kq = np.where(valid[q])[0]; Q = load(np.array([q]))[0, kq]; out = []
    for s in range(0, len(pool), chunk):
        ix = pool[s:s + chunk]; D = load(ix); S = (Q @ D.reshape(-1, D.shape[2]).T).reshape(len(Q), len(ix), -1); S[:, ~valid[ix]] = -1.0
        j = S.argmax(2); v0 = np.take_along_axis(S, j[..., None], 2)[..., 0]; np.put_along_axis(S, j[..., None], -2.0, 2); v1 = S.max(2)
        good = (np.sqrt(np.clip(2 - 2 * v0, 0, None)) < .75 * np.sqrt(np.clip(2 - 2 * v1, 0, None))) & (v1 > -1)
        for r in np.where(good.sum(0) >= a.min_match)[0]:
            g = good[:, r]; A, B = kp[q, kq[g], :2], kp[ix[r], j[:, r][g], :2]; M, m = cv2.estimateAffinePartial2D(A, B, method=cv2.RANSAC, ransacReprojThreshold=4.0, maxIters=2000, confidence=.995)
            if M is None: continue
            sc = float(np.hypot(M[0, 0], M[1, 0])); k = m.ravel().astype(bool); n = len(np.unique(np.c_[A[k].round(), B[k].round()], axis=0))
            if .67 <= sc <= 1.5: out.append((int(ix[r]), n, float(np.hypot(*(M[:, 2] + (M[:, :2] - np.eye(2)) @ np.array([256, 192])))), sc, float(np.degrees(np.arctan2(M[1, 0], M[0, 0]))), float(np.ptp(A[k], axis=0).prod() / (512 * 384))))
    return out


kind, k, n = a.part[0], int(a.part[1]), int(a.part[2]); t0 = time.time(); rows = []; pairs = 0
if kind == 'within':                                     # every pair of the class once; the queries are dealt out so that the parts take the same time
    todo = [(q, kept[(cls[kept] == cls[q]) & (kept > q)]) for q in kept][k::n]
else:
    tr = np.array([i for i in kept if files[i] not in test]); todo = []
    for q in [i for i in kept if files[i] in test][k::n]:
        oth = tr[cls[tr] != cls[q]]; todo.append((q, np.sort(np.random.default_rng([0, int(q)]).choice(oth, min(int((cls[tr] == cls[q]).sum()), len(oth)), replace=False))))
for c, (q, pool) in enumerate(todo, 1):
    pairs += len(pool); rows += [dict(a=files[q], b=files[i], inliers=m, shift=round(s, 1), scale=round(z, 3), rotation=round(w, 2), spread=round(p, 3)) for i, m, s, z, w, p in (links(q, pool) if len(pool) else [])]
    if c % 100 == 0: print(kind, k, c, 'of', len(todo), f'{time.time() - t0:.0f}s', flush=True)
pd.DataFrame(rows, columns=['a', 'b', 'inliers', 'shift', 'scale', 'rotation', 'spread']).to_csv(f'{a.out}/links_{kind}_{k}_{n}.csv', index=False); json.dump(dict(pairs=pairs, queries=len(todo)), open(f'{a.out}/links_{kind}_{k}_{n}.json', 'w')); print(kind, k, 'finished', pairs, 'pairs', len(rows), 'candidates', f'{time.time() - t0:.0f}s', flush=True)
