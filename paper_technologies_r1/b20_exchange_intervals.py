"""B20. Who decides when the leukocytes and the background come from different classes (b19)? For each locked model: share of the answers with the class of the background minus
share with the class of the leukocytes, and its 95% interval from 10,000 bootstrap draws of whole identity groups of the image that gives the leukocytes (the three donors of an image stay together).
Usage: python b20_exchange_intervals.py <results of b19> <test_identity_groups.json> <output csv>"""
import glob, json, sys
import numpy as np, pandas as pd
R, G, O = sys.argv[1:4]; g = json.load(open(G)); g = g.get('groups', g); rows = []
for f in sorted(glob.glob(f'{R}/exchange_predictions_*.csv')):
    D = pd.read_csv(f); D = D[D.condition == 'exch_other'].copy(); assert len(D) == 975, len(D)
    D['b'] = (D.pred == D.donor_class).astype(float); D['c'] = (D.pred == D.true).astype(float); D['g'] = D.file.map(g); assert D.g.notna().all(), 'image without group'
    S = D.groupby('g').agg(d=('b', 'sum'), c=('c', 'sum'), n=('b', 'size')); v = (S.d - S.c).to_numpy(); n = S.n.to_numpy(); ix = np.random.default_rng(0).integers(0, len(S), (10000, len(S)))
    t = 100 * v[ix].sum(1) / n[ix].sum(1); lo, hi = np.percentile(t, [2.5, 97.5])
    rows.append(dict(model=D.model.iloc[0], background=round(100 * D.b.mean(), 1), leukocytes=round(100 * D.c.mean(), 1), neither=round(100 * (1 - D.b.mean() - D.c.mean()), 1), difference=round(100 * v.sum() / n.sum(), 1), low=round(lo, 1), high=round(hi, 1), groups=len(S)))
T = pd.DataFrame(rows); T.to_csv(O, index=False); print(T.to_string(index=False))
