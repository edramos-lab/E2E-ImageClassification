"""Per-image analyses of the locked models from the deposited predictions (R1 review round).

Outputs (CSV, next to this script's --out dir):
  metrics_seed42.csv / metrics_3seeds.csv   accuracy, macro P/R/F1, MCC, Brier, per-class AUC
  group_bootstrap.csv                        accuracy CI at the level of file-name groups
  paired_vs_best.csv                         discordant counts and paired accuracy difference (group bootstrap)
  seed_sizes.csv                             train/validation sizes per seed (lock files)
Usage: python per_image_analysis.py --runs <locked_retrain>/runs --out <dir>
"""
import argparse, json, os, re
import numpy as np, pandas as pd
from sklearn.metrics import precision_recall_fscore_support, matthews_corrcoef, roc_auc_score

M = {'efficientnet_b0': 'EfficientNet-B0', 'efficientvit_b0': 'EfficientViT-B0', 'xception41': 'Xception41',
     'convnextv2_tiny': 'ConvNeXt V2-Tiny', 'swin_tiny_patch4_window7_224': 'Swin-Tiny',
     'inception_v4': 'Inception-v4', 'nextvit_base': 'NextViT-Base', 'deit3_base_patch16_224': 'DeiT-III-Base/16'}
CLS = ['Benign', '[Malignant] Pre-B', '[Malignant] Pro-B', '[Malignant] early Pre-B']


def group_of(f):
    c, n = f.split('/', 1)
    n = n.rsplit('.', 1)[0]
    p = None
    while p != n:
        p = n
        n = re.sub(r"\s\(\d+\)$", "", n)
        n = re.sub(r"\s-\s*copy(\s\(\d+\))?$", "", n, flags=re.I)
    return c + '/' + n


def load(runs, m, s):
    d = pd.read_csv(f'{runs}/{m}/seed{s}/test_predictions.csv')
    return d


def metrics(d):
    y, p = d['true'].values, d['pred'].values
    P = d[[f'p_{c}' for c in CLS]].values
    pr, rc, f1, _ = precision_recall_fscore_support(y, p, average='macro', zero_division=0)
    Y = np.eye(4)[y]
    auc = [roc_auc_score(Y[:, k], P[:, k]) for k in range(4)]
    return dict(acc=100 * (y == p).mean(), prec=100 * pr, rec=100 * rc, f1=100 * f1, mcc=matthews_corrcoef(y, p),
                brier=((P - Y) ** 2).sum(1).mean(), auc_min=min(auc), auc_mean=float(np.mean(auc)))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--runs', required=True); ap.add_argument('--out', required=True)
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    rows = []
    for m in M:
        for s in (42, 43, 44):
            rows.append(dict(model=M[m], seed=s, **metrics(load(a.runs, m, s))))
    df = pd.DataFrame(rows)
    df[df.seed == 42].drop(columns='seed').to_csv(f'{a.out}/metrics_seed42.csv', index=False)
    g = df.drop(columns='seed').groupby('model', sort=False).agg(['mean', 'std'])
    g.columns = ['_'.join(c) for c in g.columns]; g.to_csv(f'{a.out}/metrics_3seeds.csv')
    # group bootstrap
    rng = np.random.default_rng(0)
    d0 = {m: load(a.runs, m, 42) for m in M}
    files = d0['efficientnet_b0']['file'].values
    grp = np.array([group_of(f) for f in files]); ug, inv = np.unique(grp, return_inverse=True)
    idx = [np.where(inv == k)[0] for k in range(len(ug))]
    B = 5000
    boots = [np.concatenate([idx[k] for k in rng.integers(0, len(ug), len(ug))]) for _ in range(B)]
    corr = {m: (d0[m]['true'] == d0[m]['pred']).values.astype(float) for m in M}
    out = []
    for m in M:
        v = np.array([corr[m][b].mean() for b in boots]) * 100
        out.append(dict(model=M[m], n_groups=len(ug), acc=100 * corr[m].mean(), lo=np.percentile(v, 2.5), hi=np.percentile(v, 97.5)))
    pd.DataFrame(out).to_csv(f'{a.out}/group_bootstrap.csv', index=False)
    # paired vs each other model
    pair = []
    ms = list(M)
    for i in range(len(ms)):
        for j in range(i + 1, len(ms)):
            x, y = corr[ms[i]], corr[ms[j]]
            diff = np.array([(x[b] - y[b]).mean() for b in boots]) * 100
            pair.append(dict(a=M[ms[i]], b=M[ms[j]], a_only=int(((x == 1) & (y == 0)).sum()), b_only=int(((x == 0) & (y == 1)).sum()),
                             diff=100 * (x - y).mean(), lo=np.percentile(diff, 2.5), hi=np.percentile(diff, 97.5)))
    pd.DataFrame(pair).to_csv(f'{a.out}/paired_group_bootstrap.csv', index=False)
    sz = []
    for m in M:
        for s in (42, 43, 44):
            L = json.load(open(f'{a.runs}/{m}/seed{s}/lock.json'))
            sz.append(dict(model=M[m], seed=s, ratio=L['ratio'], n_subset=L['n_subset'], n_train=L['n_train'], n_val=L['n_val']))
    pd.DataFrame(sz).to_csv(f'{a.out}/seed_sizes.csv', index=False)


if __name__ == '__main__':
    main()
