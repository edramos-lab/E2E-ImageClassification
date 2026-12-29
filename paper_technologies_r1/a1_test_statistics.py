"""A1. Per-class results over the three seeds, and group-level comparison of the locked models.

Inputs
  --runs    folder runs/<model>/seed<S>/test_predictions.csv of the 24 reported runs
            (Zenodo 10.5281/zenodo.24982121, results_and_analysis.zip)
  --groups  optional JSON {file: group}. Without it the 239 file-name groups are used; with it, the identity groups
            (file-name identifier + MD5 + perceptual hash) of the corrected split.
Outputs (in --out, suffix = grouping unit)
  per_class_3seeds.csv            recall / precision / F1 of every class: mean and sample SD over seeds 42, 43, 44
  per_class_by_seed.csv           the same values for each seed, and the Benign -> early Pre-B count
  group_accuracy_<unit>.csv       accuracy with a 95% group-bootstrap interval, per model and seed
  group_pairs_<unit>.csv          28 pairs x 3 seeds: difference, percentile interval, simultaneous (max-T) interval,
                                  exact group-level sign-flip p, Holm-adjusted p
Tests
  Sign-flip: under H0 the sign of the per-group difference in correct images is exchangeable. The differences are integers,
  so the null distribution of their sum is computed exactly by convolution (no Monte Carlo error in p).
"""
import argparse, itertools, json, os, re
import numpy as np, pandas as pd

M = {'efficientvit_b0': 'EfficientViT-B0', 'efficientnet_b0': 'EfficientNet-B0', 'convnextv2_tiny': 'ConvNeXt V2-Tiny',
     'xception41': 'Xception41', 'swin_tiny_patch4_window7_224': 'Swin-Tiny', 'nextvit_base': 'NextViT-Base',
     'inception_v4': 'Inception-v4', 'deit3_base_patch16_224': 'DeiT-III-Base/16'}
CLS = ['Benign', 'Pre-B', 'Pro-B', 'early Pre-B']            # index order of the prediction files
SEEDS = (42, 43, 44)
B = 20000


def name_group(f):
    """Wide file-name rule of prepare_dataset.py: strip the crop index and the copy suffix."""
    c, n = f.split('/', 1); n = n.rsplit('.', 1)[0]; p = None
    while p != n:
        p = n
        n = re.sub(r"\s\(\d+\)$", "", n)
        n = re.sub(r"\s-\s*copy(\s\(\d+\))?$", "", n, flags=re.I)
    return c + '/' + n


def exact_signflip(d):
    """Exact two-sided sign-flip p-value for integer per-group differences d."""
    s = abs(int(d.sum())); v = np.abs(d[d != 0]).astype(int)
    if v.size == 0: return 1.0
    pmf = np.array([1.0])                                      # support -m..m, step 1, centred
    for k in v:
        new = np.zeros(len(pmf) + 2 * k)
        new[:len(pmf)] += 0.5 * pmf; new[2 * k:] += 0.5 * pmf
        pmf = new
    m = (len(pmf) - 1) // 2
    return float(min(1.0, pmf[np.abs(np.arange(-m, m + 1)) >= s].sum()))


def holm(p):
    p = np.asarray(p); o = np.argsort(p); adj = np.empty(len(p)); run = 0.0
    for r, i in enumerate(o):
        run = max(run, (len(p) - r) * p[i]); adj[i] = min(1.0, run)
    return adj


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--runs', required=True); ap.add_argument('--out', required=True); ap.add_argument('--groups')
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    D = {(m, s): pd.read_csv(f'{a.runs}/{m}/seed{s}/test_predictions.csv') for m in M for s in SEEDS}
    files = D[('efficientvit_b0', 42)]['file'].tolist()
    y = D[('efficientvit_b0', 42)]['true'].to_numpy()
    for k, d in D.items():
        assert d['file'].tolist() == files and (d['true'].to_numpy() == y).all(), k
    assert np.bincount(y).tolist() == [51, 96, 80, 98], np.bincount(y)

    # ---------- per class, three seeds
    rows = []
    for (m, s), d in D.items():
        p = d['pred'].to_numpy()
        for c in range(4):
            tp = ((p == c) & (y == c)).sum(); rec = tp / (y == c).sum(); pre = tp / max(1, (p == c).sum())
            rows.append(dict(model=M[m], seed=s, cls=CLS[c], recall=100 * rec, precision=100 * pre,
                             f1=100 * (2 * pre * rec / (pre + rec) if tp else 0.0),
                             benign_as_early_preB=int(((y == 0) & (p == 3)).sum()) if c == 0 else '',
                             malignant_as_benign=int(((y != 0) & (p == 0)).sum()) if c == 0 else '', errors=int((p != y).sum())))
    R = pd.DataFrame(rows); R.to_csv(f'{a.out}/per_class_by_seed.csv', index=False)
    G = R.groupby(['model', 'cls'], sort=False)[['recall', 'precision', 'f1']].agg(['mean', 'std'])
    G.columns = ['_'.join(c) for c in G.columns]; G.round(2).to_csv(f'{a.out}/per_class_3seeds.csv')

    # ---------- group level
    if a.groups:
        gm = json.load(open(a.groups)); grp = np.array([gm[f] for f in files]); unit = 'identity'
    else:
        grp = np.array([name_group(f) for f in files]); unit = 'filename'
    ug, inv = np.unique(grp, return_inverse=True); ng = len(ug); n = np.bincount(inv)
    print(f'{unit} groups: {ng}; largest {n.max()} images; single-image groups {(n == 1).sum()}')
    W = np.random.default_rng(0).multinomial(ng, np.full(ng, 1 / ng), size=B).astype(np.int64)   # integer products: exact, no BLAS
    wn = W @ n
    acc_rows, pair_rows = [], []
    for s in SEEDS:
        ok = np.stack([(D[(m, s)]['pred'].to_numpy() == y) for m in M], 1).astype(np.int64)   # images x models
        gc = np.stack([np.rint(np.bincount(inv, ok[:, j])).astype(np.int64) for j in range(len(M))], 1)   # groups x models
        boot = 100 * (W @ gc) / wn[:, None]; acc = 100 * ok.mean(0)
        for j, m in enumerate(M):
            lo, hi = np.percentile(boot[:, j], [2.5, 97.5])
            acc_rows.append(dict(model=M[m], seed=s, unit=unit, n_groups=ng, acc=acc[j], lo=lo, hi=hi))
        pairs = list(itertools.combinations(range(len(M)), 2)); ms = list(M)
        diff = np.array([acc[i] - acc[j] for i, j in pairs]); bd = np.stack([boot[:, i] - boot[:, j] for i, j in pairs], 1)
        se = bd.std(0, ddof=1); c95 = np.quantile((np.abs(bd - diff) / se).max(1), 0.95)
        p = np.array([exact_signflip(gc[:, i] - gc[:, j]) for i, j in pairs]); ph = holm(p)
        for k, (i, j) in enumerate(pairs):
            lo, hi = np.percentile(bd[:, k], [2.5, 97.5])
            pair_rows.append(dict(seed=s, unit=unit, a=M[ms[i]], b=M[ms[j]], diff=diff[k], lo=lo, hi=hi,
                                  sim_lo=diff[k] - c95 * se[k], sim_hi=diff[k] + c95 * se[k], p_exact=p[k], p_holm=ph[k],
                                  sig_holm=bool(ph[k] < 0.05), sig_simultaneous=bool((diff[k] - c95 * se[k]) * (diff[k] + c95 * se[k]) > 0)))
        print(f'seed {s}: max-T critical value {c95:.2f}; Holm-significant pairs {int((ph < .05).sum())} of 28')
    A = pd.DataFrame(acc_rows); P = pd.DataFrame(pair_rows)
    A.round(3).to_csv(f'{a.out}/group_accuracy_{unit}.csv', index=False); P.to_csv(f'{a.out}/group_pairs_{unit}.csv', index=False)

    # ---------- report
    print('\nRecall per class, mean then SD over 3 seeds'); print(G['recall_mean'].unstack().round(1).to_string())
    print(G['recall_std'].unstack().round(1).to_string())
    b = R[R.cls == 'Benign']
    print('\nBenign -> early Pre-B by seed'); print(b.pivot(index='model', columns='seed', values='benign_as_early_preB').to_string())
    print('\nMalignant -> Benign by seed'); print(b.pivot(index='model', columns='seed', values='malignant_as_benign').to_string())
    print('\nSeed 42, group intervals'); print(A[A.seed == 42][['model', 'acc', 'lo', 'hi']].round(1).to_string(index=False))
    s42 = P[(P.seed == 42) & (P.p_exact < 0.05)].sort_values('p_exact')
    print('\nSeed 42, pairs with uncorrected p < 0.05'); print(s42[['a', 'b', 'diff', 'lo', 'hi', 'sim_lo', 'sim_hi', 'p_exact', 'p_holm', 'sig_simultaneous']].round(4).to_string(index=False))
    c = P.groupby(['a', 'b'], sort=False).sig_holm.sum()
    print('\nPairs Holm-significant in how many of the 3 seeds:', c.value_counts().to_dict()); print(c[c > 1].to_string())


if __name__ == '__main__':
    main()
