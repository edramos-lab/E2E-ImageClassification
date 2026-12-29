"""B17. Class composition of the images that every locked run was trained and validated on, next to its errors.

The subsets of r* are drawn by whole identity groups, so they need not keep the class proportions. Everything is read from the lock files and the archived predictions; nothing is trained.
The validation slices of the paper were made with StratifiedGroupKFold(shuffle=True) of scikit-learn 1.7.2, which balances the classes poorly when the groups are large; --check repeats that call with the installed
version and reports whether the slice is the archived one (it is with 1.7.2).

Usage: python b17_locked_subsets.py --runs <runs dir> --groups groups_train.json --out <dir> [--check]
"""
import argparse, glob, json, os
from collections import Counter
import numpy as np, pandas as pd

ap = argparse.ArgumentParser(); [ap.add_argument('--' + k, required=True) for k in ('runs', 'groups', 'out')]; ap.add_argument('--check', action='store_true'); a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
G = json.load(open(a.groups)); grp = dict(zip(G['keys'], G['groups'])); C = ['Benign', '[Malignant] Pre-B', '[Malignant] Pro-B', '[Malignant] early Pre-B']; S = ['benign', 'pre_b', 'pro_b', 'early_pre_b']; base = lambda p: '/'.join(p.split('/')[-2:]); cl = lambda k: C.index(k.split('/')[0])
count = lambda v: np.bincount([cl(k) for k in v], minlength=4); whole = count(G['keys']); print('whole training set', whole.tolist(), (100 * whole / whole.sum()).round(1).tolist(), f'imbalance ratio {whole.max() / whole.min():.2f}'); R, E, seen = [], [], {}
for f in sorted(glob.glob(f'{a.runs}/*/seed*/lock.json')):
    m, s = f.split('/')[-3], int(f.split('/')[-2][4:]); d = json.load(open(f)); tr, va = ([base(q) for q in d[k]] for k in ('train_files', 'val_files')); r = .1 if len(tr) < 400 else .25; key = (r, s); h = (tuple(sorted(tr)), tuple(sorted(va)))
    assert seen.setdefault(key, h) == h, 'the models with one ratio and seed must share their images'; c, v = count(tr), count(va)
    p = pd.read_csv(os.path.dirname(f) + '/test_predictions.csv'); y, q = p.true.to_numpy(), p.pred.to_numpy(); E.append(dict(model=m, ratio=r, seed=s, accuracy=100 * (y == q).mean(), errors=int((y != q).sum()), benign_as_early_pre_b=int(((y == 0) & (q == 3)).sum()), malignant_as_benign=int(((y > 0) & (q == 0)).sum()), benign_recall=100 * (q[y == 0] == 0).mean()))
    if len([1 for x in R if (x['ratio'], x['seed']) == key]): continue
    n = Counter(str(grp[k]) for k in tr); R.append(dict(ratio=r, seed=s, n_train=len(tr), n_val=len(va), **{f'train_{k}': int(x) for k, x in zip(S, c)}, **{f'share_{k}': round(100 * x / c.sum(), 1) for k, x in zip(S, c)}, imbalance_ratio=round(c.max() / c.min(), 2), groups=len(n), largest_group=max(n.values()), **{f'val_{k}': int(x) for k, x in zip(S, v)}))
    if a.check:
        import sklearn; from sklearn.model_selection import StratifiedGroupKFold
        side = sorted(tr + va); yy, gg = np.array([cl(k) for k in side]), np.array([str(grp[k]) for k in side])
        ok = [(ns, k) for ns in (7, 5, 4) for k in range(40) if {side[i] for i in next(StratifiedGroupKFold(ns, shuffle=True, random_state=s + 1000 * k).split(yy, yy, gg))[1]} == set(va)]; print('scikit-learn', sklearn.__version__, key, 'slice found with (folds, try):', ok[:1])
R, E = pd.DataFrame(R).sort_values(['ratio', 'seed']), pd.DataFrame(E); R.to_csv(f'{a.out}/locked_subsets.csv', index=False); E.to_csv(f'{a.out}/errors_by_run.csv', index=False); print(R.to_string(index=False)); print(E.groupby(['ratio', 'seed']).agg(models=('model', 'size'), accuracy=('accuracy', 'mean'), errors=('errors', 'sum'), benign_as_early_pre_b=('benign_as_early_pre_b', 'sum'), malignant_as_benign=('malignant_as_benign', 'sum'), benign_recall=('benign_recall', 'mean')).round(1).to_string()); print(E.groupby('seed')[['errors', 'benign_as_early_pre_b']].sum().to_string())
