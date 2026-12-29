"""B26. E1 (nested cross-validation) next to the two runs of the capture-block rule with the locked configurations (`full` in E2, `plain` in E4): on all the images, on the block of amendment 13 and on the
others (PROTOCOL.md, amendments 12, 13 and 15). Descriptive, without p values; the planned interval of E1 is in b22, and the planned interval and test of E2 - E1 are in b23.
  nested_by_part.csv   accuracy and errors of E1, `full` and `plain`, and the differences full - E1, plain - E1 and plain - full
  nested_by_fold.csv   configuration chosen in each outer fold, with its accuracy at the chosen epoch and at the last one
  summary.json         the numbers quoted in the text
Usage: python b26_nested_by_part.py <folder with nested_*.csv and control_predictions.csv> <blocks.json> <selection.json> <results folder> <output folder>"""
import json, os, sys
import numpy as np, pandas as pd
S, B, L, R, O = sys.argv[1:6]; os.makedirs(O, exist_ok=True); pd.set_option('display.width', 240); pd.set_option('display.max_columns', 40)
NAME = dict(efficientvit_b0='EfficientViT-B0', efficientnet_b0='EfficientNet-B0', convnextv2_tiny='ConvNeXt V2-Tiny', xception41='Xception41', swin_tiny_patch4_window7_224='Swin-Tiny', nextvit_base='NextViT-Base', inception_v4='Inception-v4', deit3_base_patch16_224='DeiT-III-Base/16')
CN = ['Benign', 'Pre-B', 'Pro-B', 'early Pre-B']; parts = ('all', 'block', 'others'); rng = lambda s, d=1: [round(float(np.min(s)), d), round(float(np.max(s)), d)]
block, lock, W = json.load(open(B)), json.load(open(L))['config'], json.load(open(f'{R}/b24/look.json'))['block']
N, U = pd.read_csv(f'{S}/nested_predictions.csv', usecols=['model', 'fold', 'file', 'true', 'pred']), pd.read_csv(f'{S}/nested_outer.csv')
C = pd.read_csv(f'{S}/control_predictions.csv', usecols=['arm', 'view', 'ratio', 'model', 'fold', 'file', 'true', 'pred']); C = C[(C.arm == 'blocks') & (C.ratio == 1.0) & C['view'].isin(['full', 'plain'])]
rows, folds, rec = {}, [], {}
for m, name in NAME.items():
    n, u = N[N.model == m].set_index('file'), U[U.model == m]
    if len(n) != 2877 or len(u) != 5: print('incomplete, left out:', name, len(n), len(u)); continue
    runs = dict(nested=n, **{v: d.set_index('file').loc[n.index] for v, d in C[C.model == m].groupby('view')}); assert set(runs) == {'nested', 'full', 'plain'} and all(len(d) == 2877 and (d.true == n.true).all() and (d.fold == n.fold).all() for d in runs.values()), m
    here = np.array([block[f] == W for f in n.index]); assert here.sum() == 140; row = {}
    for r, d in runs.items():
        ok = (d.pred == d.true).to_numpy()
        for p, z in zip(parts, (np.ones(2877, bool), here, ~here)): row[f'{r}_{p}'], row[f'{r}_errors_{p}'] = 100 * ok[z].mean(), int((~ok[z]).sum())
    row |= {f'{a}_minus_{b}_{p}': row[f'{a}_{p}'] - row[f'{b}_{p}'] for a, b in (('full', 'nested'), ('plain', 'nested'), ('plain', 'full')) for p in parts}
    row['nested_last_epoch'] = 100 * np.average(u.acc_last, weights=u.n_score); same = np.isclose(u.lr, lock[m]['lr']) & (u.batch == lock[m]['batch']); row['folds_with_the_locked_pair'], row['distinct_pairs'], row['folds_with_the_locked_rate'] = int(same.sum()), int(u.groupby(['lr', 'batch']).ngroups), int(np.isclose(u.lr, lock[m]['lr']).sum()); rows[name] = row
    rec[name] = 100 * (n.pred == n.true).groupby(n.true).mean()
    folds += [dict(model=name, fold=int(q.fold), lr=q.lr, batch=int(q.batch), locked_lr=lock[m]['lr'], locked_batch=lock[m]['batch'], inner_accuracy=100 * q.inner_acc, accuracy=100 * q.acc, accuracy_last_epoch=100 * q.acc_last, best_epoch=int(q.best_epoch), n_train=int(q.n_train), n_val=int(q.n_val), n_score=int(q.n_score)) for q in u.sort_values('fold').itertuples()]
D, F, K = pd.DataFrame(rows).T, pd.DataFrame(folds), pd.DataFrame(rec).T.set_axis(CN, axis=1); assert len(D), 'no network is complete'
for f, c in ((f'{R}/b22/nested_accuracy.csv', 'accuracy'), (f'{R}/b23/selection_optimism.csv', 'step_configuration')):                                     # same numbers as the planned analyses
    if os.path.exists(f):
        t = pd.read_csv(f); t = t[t.model.isin([k for k, v in NAME.items() if v in D.index])]; q = D.loc[t.model.map(NAME), 'nested_all' if c == 'accuracy' else 'full_minus_nested_all'].to_numpy(float); assert np.abs(q - t[c].to_numpy()).max() < 1e-2, f; print('equal to', f, len(t), 'networks')
D.round(6).to_csv(f'{O}/nested_by_part.csv'); F.round(4).to_csv(f'{O}/nested_by_fold.csv', index=False); E = lambda r, p: int(D[f'{r}_errors_{p}'].sum())
print(f'\n{len(D)} of 8 networks'); print(D[[f'{r}_{p}' for r in ('nested', 'full', 'plain') for p in parts]].astype(float).round(1).to_string()); print('\ndifferences, points'); print(D[[c for c in D if '_minus_' in c]].astype(float).round(2).to_string())
print('\nrecall by class (%)'); print(K.round(1).to_string()); print('\nconfigurations'); print(D[['nested_last_epoch', 'folds_with_the_locked_pair', 'folds_with_the_locked_rate', 'distinct_pairs']].astype(float).round(1).to_string()); print(F.pivot(index='model', columns='fold', values='accuracy').loc[D.index].round(1).to_string())
J = dict(networks=len(D), accuracy={r: {p: rng(D[f'{r}_{p}']) for p in parts} for r in ('nested', 'full', 'plain')}, errors={r: {p: E(r, p) for p in parts} for r in ('nested', 'full', 'plain')}, share_block={r: round(100 * E(r, 'block') / E(r, 'all'), 1) for r in ('nested', 'full', 'plain')},
         differences={k: {p: rng(D[f'{k}_{p}']) for p in parts} for k in ('full_minus_nested', 'plain_minus_nested', 'plain_minus_full')}, means={k: {p: round(float(D[f'{k}_{p}'].mean()), 2) for p in parts} for k in ('full_minus_nested', 'plain_minus_nested', 'plain_minus_full')},
         positive={k: int((D[f'{k}_all'] > 0).sum()) for k in ('full_minus_nested', 'plain_minus_nested')}, last_epoch=rng(D.nested_last_epoch), recall={c: rng(K[c]) for c in CN}, folds_with_the_locked_pair=[int(D.folds_with_the_locked_pair.sum()), 5 * len(D)], folds_with_the_locked_rate=[int(D.folds_with_the_locked_rate.sum()), 5 * len(D)],
         fold_accuracy={int(k): rng(v) for k, v in F.groupby('fold').accuracy}, fold_of_the_block=sorted({int(k) for k in N[N.file.map(block) == W].fold}))
json.dump(J, open(f'{O}/summary.json', 'w'), indent=1); print('\n', json.dumps(J, indent=1))
