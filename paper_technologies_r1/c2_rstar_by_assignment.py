"""C2. Data-efficiency optimum r* of every architecture for each fold assignment (0, 1, 2) and pooled, from the fold results of File S2.
Usage: python c2_rstar_by_assignment.py --cv <folder with cv_seed0..2.csv and selection.json> --out <csv>"""
import argparse, json
import numpy as np, pandas as pd
P = {'xception41': 24.929, 'inception_v4': 41.149, 'efficientnet_b0': 4.013, 'convnextv2_tiny': 27.87, 'deit3_base_patch16_224': 85.819, 'swin_tiny_patch4_window7_224': 27.522, 'efficientvit_b0': 2.134, 'nextvit_base': 43.798}
ap = argparse.ArgumentParser(); ap.add_argument('--cv', required=True); ap.add_argument('--out', required=True); a = ap.parse_args()
D = pd.concat([pd.read_csv(f'{a.cv}/cv_seed{s}.csv') for s in (0, 1, 2)]); cfg = json.load(open(f'{a.cv}/selection.json'))['config']; rows = []
for m, c in cfg.items():
    g = D[(D.model == m) & np.isclose(D.lr, c['lr']) & (D.batch == c['batch'])]; f = g.groupby(['cv_seed', 'ratio']).best_val_acc.agg(['mean', 'std']).reset_index()
    pool = f.groupby('ratio')[['mean', 'std']].mean().reset_index().assign(cv_seed='pooled'); r = {'model': m}
    for k, z in list(f.groupby('cv_seed')) + [('pooled', pool)]:
        d = z['mean'] ** 2 / np.sqrt(P[m]) / np.sqrt(z.ratio) / np.sqrt(1 + z['std'] / 1e-3); r[f'r_star_{k}'] = z.ratio[d.idxmax()]
    rows.append(r)
R = pd.DataFrame(rows); R.to_csv(a.out, index=False); print(R.to_string(index=False))
