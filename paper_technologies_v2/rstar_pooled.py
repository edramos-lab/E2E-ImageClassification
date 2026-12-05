"""Locked ratio r* by the pooled rule of cv_rerun/rstar_rule.md.

For each model, the folds of the three fold assignments (cv_seed 0, 1, 2) at the frozen (lr, batch) of selection.json
give three 5-fold means and three 5-fold SDs of best_val_acc per ratio. The pooled mean and SD are the averages of
the three; r* maximizes DERMS-R = A^2 / (sqrt(P/P0) sqrt(r) sqrt(1 + s/sigma0)) over the four ratios (ties: smaller r).

Usage: python rstar_pooled.py --cv cv_rerun --sel cv_rerun/selection.json --out cv_rerun/rstar
Writes rstar.json (model -> r*), rstar_table.csv (every model, ratio, assignment), rstar_pooled.csv, rstar_agreement.json.
"""
import argparse, json, os
import numpy as np, pandas as pd

P4 = {'efficientvit_b0': 2.134, 'efficientnet_b0': 4.013, 'xception41': 24.929, 'swin_tiny_patch4_window7_224': 27.522,
      'convnextv2_tiny': 27.870, 'inception_v4': 41.149, 'nextvit_base': 43.798, 'deit3_base_patch16_224': 85.819}
RATIOS = [0.1, 0.25, 0.5, 1.0]


def derms(a, P, r, s, P0=1e6, s0=1e-3):
    return a ** 2 / (np.sqrt(P * 1e6 / P0) * np.sqrt(r) * np.sqrt(1 + s / s0))


def argmax_ratio(df):
    """df: rows (ratio, derms_r) of one model. Ties go to the smaller ratio."""
    df = df.sort_values('ratio')
    return float(df.loc[df.derms_r.idxmax(), 'ratio'])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--cv', required=True); ap.add_argument('--sel', required=True); ap.add_argument('--out', required=True)
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    sel = json.load(open(a.sel))['config']
    rows = []
    for s in (0, 1, 2):
        d = pd.read_csv(f'{a.cv}/cv_seed{s}.csv')
        for m, c in sel.items():
            x = d[(d.model == m) & np.isclose(d.lr, c['lr']) & (d.batch == c['batch'])]
            g = x.groupby('ratio').best_val_acc.agg(['mean', 'std', 'count']).reset_index()
            assert len(g) == 4 and (g['count'] == 5).all(), (s, m, g)
            for r in g.itertuples():
                rows.append(dict(model=m, cv_seed=s, ratio=r.ratio, mean=r.mean, sd=r.std))
    t = pd.DataFrame(rows)
    t['params_M'] = t.model.map(P4)
    t['derms_r'] = [derms(r['mean'], r.params_M, r.ratio, r.sd) for _, r in t.iterrows()]
    t.to_csv(f'{a.out}/rstar_table.csv', index=False)
    p = t.groupby(['model', 'ratio']).agg(mean=('mean', 'mean'), sd=('sd', 'mean')).reset_index()
    p['params_M'] = p.model.map(P4)
    p['derms_r'] = [derms(r['mean'], r.params_M, r.ratio, r.sd) for _, r in p.iterrows()]
    p['is_r_star'] = False
    star = {}
    for m in sel:
        k = argmax_ratio(p[p.model == m]); star[m] = k
        p.loc[(p.model == m) & (p.ratio == k), 'is_r_star'] = True
    p.to_csv(f'{a.out}/rstar_pooled.csv', index=False)
    json.dump(star, open(f'{a.out}/rstar.json', 'w'), indent=1)
    per = {s: {m: argmax_ratio(t[(t.model == m) & (t.cv_seed == s)]) for m in sel} for s in (0, 1, 2)}
    agree = {f'cv_seed{s}': int(sum(per[s][m] == star[m] for m in sel)) for s in per}
    pair = {f'{i}-{j}': int(sum(per[i][m] == per[j][m] for m in sel)) for i, j in ((0, 1), (0, 2), (1, 2))}
    json.dump(dict(pooled=star, per_assignment=per, agree_with_pooled=agree, agree_between_assignments=pair),
              open(f'{a.out}/rstar_agreement.json', 'w'), indent=1)
    order = p[p.is_r_star].sort_values('derms_r', ascending=False)
    print(order[['model', 'params_M', 'ratio', 'mean', 'sd', 'derms_r']].to_string())
    print('per assignment:', per); print('agree with pooled:', agree, 'between:', pair)


if __name__ == '__main__':
    main()
