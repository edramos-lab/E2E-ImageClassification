"""B23. How much of the cross-validated accuracy of the paper comes from its own choices (E1 against E2, the revision), written before any outer fold of E1 was scored
(PROTOCOL.md, amendment 12). Steps at r = 1.0, accuracy pooled over the 2,877 images: Stage 2 of the paper (epoch and configuration chosen on the scored images, identity groups); E2 `grouped` (epoch chosen
on a separate slice); E2 `blocks` (capture blocks held out); E1 (configuration chosen inside each outer fold too). The last step is the like-for-like comparison: paired by image, interval from 10,000 bootstrap
draws of whole capture blocks, exact sign-flip test on the block differences, Holm over the architectures.
Usage: python b23_selection_optimism.py <OUT of run_gpu.sh> <blocks.json> <cv_seed0.csv> <selection.json> <output folder>"""
import json, os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from a1_test_statistics import exact_signflip, holm
S, B, V, L, O = sys.argv[1:6]; os.makedirs(O, exist_ok=True); block, lock = json.load(open(B)), json.load(open(L))['config']
N, U, C = (pd.read_csv(f'{S}/{f}.csv') for f in ('nested_predictions', 'nested_outer', 'control_predictions')); C = C[(C['view'] == 'full') & (C.ratio == 1.0) & C.arm.isin(['grouped', 'blocks'])]
P = pd.read_csv(V); P = P[P.ratio == 1.0]; rows = []
for m in sorted(set(N.model) & set(C.model)):
    n = N[N.model == m].set_index('file'); arm = {a: d.set_index('file') for a, d in C[C.model == m].groupby('arm')}; u = U[U.model == m]
    if len(n) != 2877 or len(u) != 5 or any(len(arm.get(a, [])) != 2877 for a in ('grouped', 'blocks')): print('incomplete, left out:', m); continue
    assert all(set(d.index) == set(n.index) and (d.true.loc[n.index] == n.true).all() for d in arm.values()) and (arm['blocks'].fold.loc[n.index] == n.fold).all(), (m, 'the outer folds differ')
    lr, bs = lock[m]['lr'], lock[m]['batch']; s = P[(P.model == m) & np.isclose(P.lr, lr) & (P.batch == bs)]; assert sorted(s.fold) == [1, 2, 3, 4, 5] and s.n_val.sum() == 2877, m
    ok = lambda d: (d.pred == d.true).astype(int); e1, g, b = ok(n), ok(arm['grouped']).loc[n.index], ok(arm['blocks']).loc[n.index]
    t = pd.DataFrame(dict(d=b - e1, u=[block[f] for f in n.index])).groupby('u').d.agg(['sum', 'size']); d, k = t['sum'].to_numpy(), t['size'].to_numpy(); ix = np.random.default_rng(0).integers(0, len(t), (10000, len(t)))
    lo, hi = np.percentile(100 * d[ix].sum(1) / k[ix].sum(1), [2.5, 97.5]); paper = 100 * np.average(s.best_val_acc, weights=s.n_val)
    rows.append(dict(model=m, paper_stage2=paper, e2_grouped=100 * g.mean(), e2_blocks=100 * b.mean(), e1_nested=100 * e1.mean(), step_epoch=paper - 100 * g.mean(), step_blocks=100 * (g.mean() - b.mean()), step_configuration=100 * (b.mean() - e1.mean()), low=lo, high=hi,
                     p=exact_signflip(d), only_locked_right=int(((b == 1) & (e1 == 0)).sum()), only_nested_right=int(((b == 0) & (e1 == 1)).sum()), folds_with_the_locked_pair=int((np.isclose(u.lr, lr) & (u.batch == bs)).sum()), locked=f'{lr:g}/{bs}',
                     chosen=' '.join(f'{a:g}/{c}' for a, c in zip(u.lr, u.batch))))
D = pd.DataFrame(rows); assert len(D), 'no architecture is complete in both experiments'; D['p_holm'] = holm(D.p.to_numpy()); D.to_csv(f'{O}/selection_optimism.csv', index=False, float_format='%.5g'); print(D.round(3).to_string(index=False))
print('means:', D[['paper_stage2', 'e2_grouped', 'e2_blocks', 'e1_nested', 'step_epoch', 'step_blocks', 'step_configuration']].mean().round(2).to_dict())
