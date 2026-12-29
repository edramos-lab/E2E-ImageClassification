"""A3. What DERMS-R measures, and whether it selects better than simpler rules.

Everything that SELECTS uses validation accuracy (pooled grouped folds) and cost (parameters, Jetson FP16 latency, energy).
The test accuracy of the locked models is only read afterwards, to judge the choices. The DERMS-R equation is not changed.

(1) ln(DERMS-R) = 2 ln A - 0.5 ln P - 0.5 ln r - 0.5 ln(1 + s/sigma0): share of its variance across the eight models due to each term.
(2) Rank correlation of DERMS-R with size, latency, energy, validation accuracy, and test accuracy.
(3) Architecture choice: Pareto front, smallest model within X points of the best, TOPSIS and a weighted sum
    (equal weights and 20,000 random weightings).
(4) Data fraction: r* of DERMS-R against the smallest r whose accuracy is within X points of the accuracy at r = 1.

Usage: python a3_dermsr_vs_alternatives.py --derms derms_r_by_architecture_ratio.csv --jetson jetson_locked8_table.csv --seeds accuracy_by_seed.csv --out <dir>
"""
import argparse, os
import numpy as np, pandas as pd


def spearmanr(x, y):
    """Spearman correlation: Pearson correlation of the mid-ranks (same value as scipy.stats.spearmanr)."""
    return (float(np.corrcoef(pd.Series(np.asarray(x)).rank(), pd.Series(np.asarray(y)).rank())[0, 1]),)


NAME = {'efficientvit_b0': 'EfficientViT-B0', 'efficientnet_b0': 'EfficientNet-B0', 'convnextv2_tiny': 'ConvNeXt V2-Tiny', 'xception41': 'Xception41',
        'swin_tiny_patch4_window7_224': 'Swin-Tiny', 'nextvit_base': 'NextViT-Base', 'inception_v4': 'Inception-v4', 'deit3_base_patch16_224': 'DeiT-III-Base/16'}
S0 = 1e-3
ap = argparse.ArgumentParser()
for x in ('derms', 'jetson', 'seeds', 'out'): ap.add_argument('--' + x, required=True)
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)

D = pd.read_csv(a.derms); D['name'] = D.model.map(NAME)
chk = D['mean'] ** 2 / (np.sqrt(D.params_M) * np.sqrt(D.ratio) * np.sqrt(1 + D['std'] / S0))
assert np.allclose(chk, D.derms_r, rtol=1e-6), 'DERMS-R does not reproduce'
J = pd.read_csv(a.jetson); J['model'] = J.model.replace({'deit_u17': 'deit3_base_patch16_224'}); J = J[J.prec == 'fp16'].set_index('model')
T = pd.read_csv(a.seeds).set_index('key')
star = D[D.is_r_star].set_index('model').loc[list(NAME)]; full = D[D.ratio == 1.0].set_index('model').loc[list(NAME)]


# ---------- (1) variance of the log-score
def terms(d):
    t = pd.DataFrame({'accuracy': 2 * np.log(d['mean']), 'size': -.5 * np.log(d.params_M), 'data fraction': -.5 * np.log(d.ratio), 'stability': -.5 * np.log(1 + d['std'] / S0)})
    return t, t.sum(axis=1)


rows = []
for lab, d in [('at r* (published ranking)', star)] + [(f'at common r = {r}', D[D.ratio == r].set_index('model').loc[list(NAME)]) for r in (0.1, 0.25, 0.5, 1.0)]:
    t, tot = terms(d); v = tot.var(ddof=1)
    rows.append(dict(setting=lab, **{k: 100 * np.cov(t[k], tot, ddof=1)[0, 1] / v for k in t}, range_factor_size=float(np.exp(t['size'].max() - t['size'].min())),
                     range_factor_accuracy=float(np.exp(t['accuracy'].max() - t['accuracy'].min())), range_factor_stability=float(np.exp(t['stability'].max() - t['stability'].min()))))
V = pd.DataFrame(rows); V.round(3).to_csv(f'{a.out}/dermsr_variance_shares.csv', index=False)
print('Share of the variance of ln(DERMS-R) across the eight models (%)'); print(V.round(2).to_string(index=False))

# ---------- (2) correlations
ix = list(NAME)
C = pd.DataFrame({'name': star.name, 'dermsr': star.derms_r, 'r_star': star.ratio, 'params_M': star.params_M, 'val_rstar': 100 * star['mean'], 'val_full': 100 * full['mean'], 'sd_full': 100 * full['std'],
                  'latency_ms': J.mean_ms.loc[ix], 'energy_mJ': J.energy_mJ_per_img.loc[ix], 'test_mean3': T['mean'].loc[ix], 'test_sd3': T['sd'].loc[ix], 'test_seed42': T.acc_seed42.loc[ix]})
C['name'] = [NAME[m] for m in ix]
print('\nSpearman correlation of DERMS-R with:', {k: round(float(spearmanr(C.dermsr, C[k])[0]), 2) for k in ('params_M', 'latency_ms', 'energy_mJ', 'val_rstar', 'val_full', 'test_mean3', 'test_seed42')})
print('Spearman of plain size (smaller first) with test_mean3:', round(float(spearmanr(-C.params_M, C.test_mean3)[0]), 2), '; of validation accuracy at r=1 with test_mean3:', round(float(spearmanr(C.val_full, C.test_mean3)[0]), 2))

# ---------- (3) choosing the architecture
crit = {'val_full': 1, 'params_M': -1, 'latency_ms': -1, 'energy_mJ': -1}


def dominated(X):
    return [[C.name.iloc[j] for j in range(len(X)) if j != i and (X[j] >= X[i]).all() and (X[j] > X[i]).any()] for i in range(len(X))]


dv = dominated(np.column_stack([C[k] * s for k, s in crit.items()]))
C['pareto_val'] = [not d for d in dv]; C['dominated_by'] = ['; '.join(d) for d in dv]
dt = dominated(np.column_stack([C.test_mean3, -C.params_M, -C.latency_ms, -C.energy_mJ]))
C['pareto_test'] = [not d for d in dt]; C['dominated_by_test'] = ['; '.join(d) for d in dt]


def topsis(vals, sign, w):
    N = vals / np.sqrt((vals ** 2).sum(0)) * w; best = np.where(sign > 0, N.max(0), N.min(0)); worst = np.where(sign > 0, N.min(0), N.max(0))
    dp, dm = np.sqrt(((N - best) ** 2).sum(1)), np.sqrt(((N - worst) ** 2).sum(1)); return dm / (dp + dm)


vals = C[list(crit)].to_numpy(float); sign = np.array(list(crit.values()))
C['topsis_equal'] = topsis(vals, sign, np.full(4, .25)); C['topsis_rank'] = C.topsis_equal.rank(ascending=False).astype(int)
# min-max utilities as a second method: the vector scaling of TOPSIS almost ignores accuracies that all lie near 99-100%
U = np.column_stack([(C[k] - C[k].min()) / (C[k].max() - C[k].min()) if s > 0 else (C[k].max() - C[k]) / (C[k].max() - C[k].min()) for k, s in crit.items()])
C['wsum_equal'] = U.mean(1); C['wsum_rank'] = C.wsum_equal.rank(ascending=False).astype(int)
Wt = np.random.default_rng(0).dirichlet(np.ones(4), 20000)
C['first_share_topsis'] = np.bincount([int(np.argmax(topsis(vals, sign, w))) for w in Wt], minlength=8) / len(Wt) * 100
C['first_share_wsum'] = np.bincount(np.einsum('wk,mk->wm', Wt, U).argmax(1), minlength=8) / len(Wt) * 100
C['dermsr_rank'] = C.dermsr.rank(ascending=False).astype(int)
C.round(4).to_csv(f'{a.out}/selection_methods.csv', index=False)
print('\nCriteria and choices'); print(C[['name', 'dermsr_rank', 'val_full', 'params_M', 'latency_ms', 'energy_mJ', 'pareto_val', 'topsis_rank', 'wsum_rank', 'first_share_topsis', 'first_share_wsum', 'test_mean3', 'test_sd3']].round(2).to_string(index=False))
print('dominated on validation:', {n: d for n, d in zip(C.name, C.dominated_by) if d})
print('Pareto front with test accuracy (3-seed mean):', C.name[C.pareto_test].tolist(), '| dominated:', {n: d for n, d in zip(C.name, C.dominated_by_test) if d})
for tol in (0.1, 0.25, 0.5, 1.0, 2.0):
    ok = C[C.val_full >= C.val_full.max() - tol]; print(f'smallest model within {tol} points of the best validation accuracy at r=1: {ok.name.loc[ok.params_M.idxmin()]} (candidates {len(ok)})')

# ---------- (4) choosing the data fraction
rows = []
for m in NAME:
    g = D[D.model == m].set_index('ratio')['mean'] * 100; row = dict(model=NAME[m], r_dermsr=star.ratio[m], loss_dermsr=g[1.0] - g[star.ratio[m]])
    for tol in (0.5, 1.0, 2.0): row[f'r_within_{tol}'] = min(r for r in g.index if g[r] >= g[1.0] - tol)
    row.update(test_mean3=T['mean'][m], test_sd3=T['sd'][m]); rows.append(row)
F = pd.DataFrame(rows); F.round(3).to_csv(f'{a.out}/fraction_rules.csv', index=False)
print('\nData fraction chosen by each rule, and validation accuracy given up by DERMS-R against r = 1 (points)'); print(F.round(2).to_string(index=False))
