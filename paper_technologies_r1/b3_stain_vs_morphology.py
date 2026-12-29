"""B3. Which measurable features separate the four classes, and does it depend on how images are grouped?

No deep network: a linear classifier (standardised multinomial logistic regression, C = 1) on features that can be named.
  background colour  red, green, blue percentiles (5, 25, 50, 75, 95) of the pixels OUTSIDE the leukocytes; scale-bar corner excluded
  glass colour       the two highest of those percentiles only: empty glass and plasma, no red cells (6 numbers per image)
  cell colour        the same percentiles inside the leukocytes
  cell morphology    colour-free: number of cells, area, eccentricity, solidity, and grey-level texture of the nucleus after standardising its mean and contrast
Data: the 2,877 training images. Folds: 5, stratified, never splitting a group. Three groupings, from the mildest to the strictest:
  identity groups    the 1,810 groups of the paper
  appearance groups  identity groups merged, within each class, by background colour into as many clusters as there are patients (25 Benign, 21 per ALL subtype)
  half the clusters  the same with half as many clusters, to see the trend
The appearance groups stand in for the missing patient identifiers. Clustering uses the background colour itself, so holding a cluster out removes the images that look
most alike: a pessimistic grouping for the colour features, by design.

The same classifiers are then fitted once on the 2,877 training images and read on the 325 test images, for comparison with the networks.

Usage: python b3_stain_vs_morphology.py --x224 x224.npy --index image_index.csv --groups groups_train.json --test test_files.txt --out <dir>
"""
import argparse, json, os, sys, warnings
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); warnings.filterwarnings('ignore')
import cv2, numpy as np, pandas as pd
from joblib import Parallel, delayed
from sklearn.cluster import AgglomerativeClustering
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from cellmask import cell_mask, nucleus

ap = argparse.ArgumentParser()
for x in ('x224', 'index', 'groups', 'test', 'out'): ap.add_argument('--' + x, required=True)
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True); cv2.setNumThreads(1)
g = json.load(open(a.groups)); keys = g['keys']; pos = {f: i for i, f in enumerate(pd.read_csv(a.index).file)}; X = np.load(a.x224, mmap_mode='r')[[pos[k] for k in keys]]
G = np.array(g['groups']); cn = ['Benign', '[Malignant] Pre-B', '[Malignant] Pro-B', '[Malignant] early Pre-B']; y = np.array([cn.index(k.split('/')[0]) for k in keys]); Q = (5, 25, 50, 75, 95)
print(len(y), 'images;', len(set(G)), 'identity groups; majority class', f'{100 * np.bincount(y).max() / len(y):.1f}%')


def feats(x):
    m = cell_mask(x).astype(bool); nu = nucleus(x); o = ~m; o[201:, 157:] = False
    bg = np.percentile(x[o], Q, axis=0).ravel() if o.sum() > 50 else np.full(15, np.nan); ce = np.percentile(x[nu > 0], Q, axis=0).ravel() if nu.sum() > 50 else np.full(15, np.nan)
    n, lab, st, _ = cv2.connectedComponentsWithStats(nu, connectivity=8); gray = cv2.cvtColor(x, cv2.COLOR_RGB2GRAY).astype(np.float32); r = []
    for k in range(1, n):
        b = (lab == k).astype(np.uint8); c, _ = cv2.findContours(b, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE); c = max(c, key=cv2.contourArea); ar = cv2.contourArea(c)
        if len(c) < 5 or ar < 40: continue
        (_, (w, h), _) = cv2.fitEllipse(c); hull = cv2.contourArea(cv2.convexHull(c)) + 1e-6; v = gray[b > 0]; z = (gray - v.mean()) / (v.std() + 1e-3)
        lo = z - cv2.GaussianBlur(z, (0, 0), 1.0); mid = cv2.GaussianBlur(z, (0, 0), 1.0) - cv2.GaussianBlur(z, (0, 0), 2.5)
        r.append([ar, np.sqrt(max(0, 1 - (min(w, h) / (max(w, h) + 1e-6)) ** 2)), ar / hull, 4 * np.pi * ar / (cv2.arcLength(c, True) ** 2 + 1e-6), lo[b > 0].std(), mid[b > 0].std(), float(((v - v.mean()) ** 3).mean() / (v.std() + 1e-3) ** 3)])
    r = np.array(r) if r else np.zeros((1, 7)); return bg, ce, np.r_[len(r), np.median(r, 0), r.std(0)]


def table(Y):
    F = Parallel(8, prefer='threads')(delayed(feats)(x) for x in Y); q = [np.stack([f[i] for f in F]) for i in range(3)]
    for v in q: v[np.isnan(v)] = np.take(np.nanmedian(v, 0), np.where(np.isnan(v))[1])
    return dict(zip(('background colour', 'glass colour', 'cell colour', 'cell morphology', 'morphology + cell colour'), (q[0], q[0][:, 9:], q[1], q[2], np.c_[q[2], q[1]])))


S = table(X); B, Ce, Mo = S['background colour'], S['cell colour'], S['cell morphology']


def appearance(per_class):
    """merge identity groups by the mean background colour of each group (Ward), within class"""
    lab = np.empty(len(y), object); Z = StandardScaler().fit_transform(B)
    for c in range(4):
        ug = np.unique(G[y == c]); C = np.stack([Z[(G == u) & (y == c)].mean(0) for u in ug]); l = AgglomerativeClustering(per_class[c], linkage='ward').fit_predict(C); d = dict(zip(ug, l))
        for i in np.where(y == c)[0]: lab[i] = f'{c}/{d[G[i]]}'
    return lab


GR = {'identity groups': G, 'appearance groups': appearance([25, 21, 21, 21]), 'half as many clusters': appearance([12, 10, 10, 10])}
json.dump(dict(zip(keys, GR['appearance groups'])), open(f'{a.out}/appearance_groups_train.json', 'w'), indent=0)
for k, v in GR.items(): s = pd.Series(v).value_counts(); print(f'{k}: {len(s)} groups, median {s.median():.0f} images, largest {s.max()}')


def run(fn, gn, seed, perm=None):
    yy = y if perm is None else perm; p = np.empty(len(y), int)
    for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=seed).split(S[fn], y, GR[gn]):
        p[te] = make_pipeline(StandardScaler(), LogisticRegression(max_iter=400)).fit(S[fn][tr], yy[tr]).predict(S[fn][te])
    return fn, gn, seed, p


R = Parallel(8)(delayed(run)(f, gn, s) for f in S for gn in GR for s in range(3)); rows = []
for f, gn, s, p in R: rows.append(dict(features=f, grouping=gn, seed=s, accuracy=100 * (p == y).mean(), balanced=100 * np.mean([(p[y == c] == c).mean() for c in range(4)]), **{'recall ' + cn[c].replace('[Malignant] ', ''): 100 * (p[y == c] == c).mean() for c in range(4)}))
D = pd.DataFrame(rows); D.round(3).to_csv(f'{a.out}/feature_probes.csv', index=False); print('\nAccuracy (%), mean of three fold assignments'); print(D.pivot_table(index='features', columns='grouping', values='accuracy', sort=False).round(1).to_string()); print('\nBalanced accuracy (%)'); print(D.pivot_table(index='features', columns='grouping', values='balanced', sort=False).round(1).to_string())
rng = np.random.default_rng(0); ug, gi = np.unique(G, return_inverse=True); first = np.array([y[gi == k][0] for k in range(len(ug))])


def null(k, seed):                                       # labels permuted freely between identity groups; whole groups keep one label
    q = np.random.default_rng(seed).permutation(first)[gi]; p = np.empty(len(y), int)
    for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=0).split(S[k], q, G): p[te] = make_pipeline(StandardScaler(), LogisticRegression(max_iter=400)).fit(S[k][tr], q[tr]).predict(S[k][te])
    return 100 * np.mean([(p[q == c] == c).mean() for c in range(4)])


for k in ('background colour', 'glass colour'):
    v = np.array(Parallel(8)(delayed(null)(k, s) for s in range(40))); print(f'{k}, labels permuted between groups (40 draws): balanced accuracy {v.mean():.1f}%, largest {v.max():.1f}% (chance 25%)')
tf = [l.strip().replace('test/', '', 1) for l in open(a.test) if l.strip()]; yt = np.array([cn.index(f.split('/')[0]) for f in tf]); St = table(np.load(a.x224, mmap_mode='r')[[pos[f] for f in tf]]); out = []
for k in S:
    p = make_pipeline(StandardScaler(), LogisticRegression(max_iter=400)).fit(S[k], y).predict(St[k]); out.append(dict(features=k, correct=int((p == yt).sum()), accuracy=100 * (p == yt).mean(), benign_recall=100 * (p[yt == 0] == 0).mean()))
    if k == 'background colour': pd.DataFrame(dict(file=tf, true=yt, pred=p)).to_csv(f'{a.out}/background_probe_test_predictions.csv', index=False)
D2 = pd.DataFrame(out); D2.round(2).to_csv(f'{a.out}/feature_probes_test.csv', index=False); print('\nFitted on the 2,877 training images, read on the 325 test images'); print(D2.round(1).to_string(index=False))
print('\nMedian background colour (R, G, B) by class:'); print(pd.DataFrame(B[:, 6:9], columns=list('RGB')).groupby(y).median().set_axis(cn).round(0).to_string())
np.savez_compressed(f'{a.out}/features.npz', background=B, cell=Ce, morphology=Mo, y=y, keys=np.array(keys))
