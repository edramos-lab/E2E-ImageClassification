"""B21. Analysis of the fine-tuned controls E2 (split rules) and E4 (views of the images), written before the first result (PROTOCOL.md, amendment 10).
Accuracy is pooled over the 2,877 images, each scored once per arm. Differences are paired by image; intervals come from 10,000 bootstrap draws of whole blocks of the order of
capture, and p values from the exact sign-flip test on the block differences, with Holm correction within each family (one model, one training fraction).
Usage: python b21_finetuned_control.py <folder with control_runs.csv and control_predictions.csv> <blocks.json> <groups_train.json> <output folder>"""
import json, os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from a1_test_statistics import exact_signflip, holm
S, B, G, O = sys.argv[1:5]; os.makedirs(O, exist_ok=True); block = json.load(open(B)); train = set(json.load(open(G))['keys']); assert len(train) == 2877 and train <= set(block); KEY = ['model', 'view', 'ratio', 'arm']
R, P = pd.read_csv(f'{S}/control_runs.csv'), pd.read_csv(f'{S}/control_predictions.csv'); assert R.epochs.nunique() == 1 and (R.pretrained == 1).all() and not P.duplicated(KEY + ['seed', 'file']).any()
P['ok'] = (P.pred == P.true).astype(int); P['block'] = P.file.map(block); assert P.block.notna().all() and set(P.file) <= train; rows, tests = [], []
full = P.groupby(KEY + ['seed']).file.nunique(); done = full[full == len(train)]; assert len(done), 'no complete arm yet'; print('incomplete arms, left out:', [i for i in full.index if i not in done.index] or 'none')
for k in done.index:
    d, r = (t.set_index(KEY + ['seed']).sort_index().loc[[k]] for t in (P, R)); f = 100 * d.groupby('fold').ok.mean(); assert len(f) == 5 == len(r)
    rec = 100 * d.groupby('true').ok.mean()
    rows.append(dict(zip(KEY + ['seed'], k)) | dict(accuracy=100 * d.ok.mean(), balanced=rec.mean(), errors=int((1 - d.ok).sum()), images=len(d), sd_folds=f.std(ddof=1), min_fold=f.min(), **{f'recall_{c}': v for c, v in enumerate(rec)},
                     n_train=r.n_train.mean(), n_val=r.n_val.mean(), scored_with_field_link=int(r.scored_with_field_link.sum()), scored_with_sibling=int(r.scored_with_sibling.sum()), best_epoch=r.best_epoch.mean(), seconds=r.seconds.sum()))
T = pd.DataFrame(rows)


def compare(a, b, family):
    q = [P.set_index(KEY + ['seed']).sort_index().loc[[k]].set_index('file') for k in (a, b)]; j = q[0][['ok', 'block']].join(q[1].ok.rename('other')); assert len(j) == len(train) and j.other.notna().all()
    g = j.assign(d=j.ok - j.other).groupby('block').agg(d=('d', 'sum'), n=('d', 'size')); d, n = g.d.to_numpy(), g.n.to_numpy(); ix = np.random.default_rng(0).integers(0, len(g), (10000, len(g)))
    lo, hi = np.percentile(100 * d[ix].sum(1) / n[ix].sum(1), [2.5, 97.5])
    tests.append(dict(family=family, model=a[0], seed=a[4], first=f'{a[3]}/{a[1]}', second=f'{b[3]}/{b[1]}', ratio=a[2], difference=100 * d.sum() / n.sum(), low=lo, high=hi, p=exact_signflip(d), blocks_that_differ=int((d != 0).sum()), blocks=len(g), only_first=int(((j.ok == 1) & (j.other == 0)).sum()), only_second=int(((j.ok == 0) & (j.other == 1)).sum())))


keys = set(done.index)
for m, s in sorted({(k[0], k[4]) for k in keys}):
    for r in sorted({k[2] for k in keys}, reverse=True):
        for arm in ('grouped', 'field', 'blocks'):
            a, b = (m, 'full', r, 'image', s), (m, 'full', r, arm, s)
            if a in keys and b in keys: compare(a, b, f'split rules, r = {r}')
    for v, w in (('plain', 'nobar'), ('nobar', 'cells')):
        a, b = (m, v, 1.0, 'blocks', s), (m, w, 1.0, 'blocks', s)
        if a in keys and b in keys: compare(a, b, 'views')
C = pd.DataFrame(tests)
if len(C): C['p_holm'] = C.groupby(['family', 'model', 'seed']).p.transform(lambda v: holm(v.to_numpy()))
T.round(3).to_csv(f'{O}/finetuned_accuracy.csv', index=False); C.to_csv(f'{O}/finetuned_differences.csv', index=False, float_format='%.5g')
print(T[KEY + ['accuracy', 'balanced', 'errors', 'sd_folds', 'n_train', 'scored_with_field_link', 'scored_with_sibling', 'best_epoch', 'seconds']].round(2).to_string(index=False)); print(C.round(4).to_string(index=False) if len(C) else 'no complete pair of arms yet')
