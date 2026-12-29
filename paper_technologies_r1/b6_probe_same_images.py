"""B6. The linear classifier of the background colour, trained on exactly the images that each locked network was trained on.

b3 fits that classifier on the 2,877 training images, whereas the locked networks saw 10% or 25% of them. Here, for each of the 24 locked runs, the same
classifier is fitted on the training files listed in the lock file of the run and read on the 325 test images, next to the accuracy of the network.
Test predictions of the networks are the archived ones. Nothing is selected.

Usage: python b6_probe_same_images.py --x224 x224.npy --index image_index.csv --runs <runs> --test test_files.txt --out <dir>
"""
import argparse, json, os, sys, warnings
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); warnings.filterwarnings('ignore')
import cv2, numpy as np, pandas as pd
from joblib import Parallel, delayed
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from cellmask import cell_mask

ap = argparse.ArgumentParser()
for x in ('x224', 'index', 'runs', 'test', 'out'): ap.add_argument('--' + x, required=True)
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True); cv2.setNumThreads(1); Q = (5, 25, 50, 75, 95)
T = pd.read_csv(a.index); pos = {f: i for i, f in enumerate(T.file)}; X = np.load(a.x224, mmap_mode='r'); cn = ['Benign', '[Malignant] Pre-B', '[Malignant] Pro-B', '[Malignant] early Pre-B']


def background(x):                                       # the 15 background colour percentiles of b3
    o = ~cell_mask(x).astype(bool); o[201:, 157:] = False; return np.percentile(x[o], Q, axis=0).ravel() if o.sum() > 50 else np.full(15, np.nan)


B = np.stack(Parallel(4, prefer='threads')(delayed(background)(np.array(x)) for x in X)); B[np.isnan(B)] = np.take(np.nanmedian(B, 0), np.where(np.isnan(B))[1])
rel = lambda f: '/'.join(f.split('/')[-2:]); lab = lambda fs: np.array([cn.index(f.split('/')[0]) for f in fs]); rows = []
te = [rel(l.strip()) for l in open(a.test) if l.strip()]; assert len(te) == 325; yt = lab(te); it = [pos[f] for f in te]
for m in sorted(os.listdir(a.runs)):
    for s in (42, 43, 44):
        d = f'{a.runs}/{m}/seed{s}'; L = json.load(open(f'{d}/lock.json')); tr = [rel(f) for f in L['train_files']]; assert not set(tr) & set(te) and len(tr) == L['n_train']
        p = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)).fit(B[[pos[f] for f in tr]], lab(tr)).predict(B[it]); N = pd.read_csv(f'{d}/test_predictions.csv')
        rows.append(dict(model=m, seed=s, n_train=len(tr), background_colour=100 * (p == yt).mean(), background_benign_recall=100 * (p[yt == 0] == 0).mean(), network=100 * (N.pred == N.true).mean()))
R = pd.DataFrame(rows); assert len(R) == 24; R.round(2).to_csv(f'{a.out}/probe_same_images.csv', index=False); print(R.round(2).to_string(index=False))
print('\nmean over three seeds'); print(R.groupby('model', sort=False)[['n_train', 'background_colour', 'background_benign_recall', 'network']].mean().round(1).to_string())
print(f"\nbackground colour range {R.background_colour.min():.1f} to {R.background_colour.max():.1f}; at least as accurate as the network in {(R.background_colour >= R.network).sum()} of 24 runs")
