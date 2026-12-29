"""B22. Analysis of E1 (nested cross-validation) and E5 (eight models on the whole training set), written before either was run (PROTOCOL.md).
E1: accuracy over the 2,877 images, each scored once, with the 95% interval from 10,000 bootstrap draws of whole blocks of the order of capture, recall by class, and accuracy after the last epoch.
E5: accuracy of every run on the 325 test images and on those without a field link to a training image; interval by identity group; all 24 runs are reported.
Usage: python b22_nested_and_full_data.py <OUT of run_gpu.sh> <blocks.json> <field_links.csv> <groups_train.json> <test_identity_groups.json> <output folder>"""
import glob, json, os, sys
import numpy as np, pandas as pd
S, B, L, G, T, O = sys.argv[1:7]; os.makedirs(O, exist_ok=True); block, tg = json.load(open(B)), json.load(open(T)); train = set(json.load(open(G))['keys'])


def interval(ok, unit):
    g = pd.DataFrame(dict(ok=np.asarray(ok, float), u=np.asarray(unit))).groupby('u').ok.agg(['sum', 'size']).to_numpy(); ix = np.random.default_rng(0).integers(0, len(g), (10000, len(g)))
    return np.percentile(100 * g[ix, 0].sum(1) / g[ix, 1].sum(1), [2.5, 97.5])


if os.path.exists(f'{S}/nested_outer.csv'):
    P, U = pd.read_csv(f'{S}/nested_predictions.csv'), pd.read_csv(f'{S}/nested_outer.csv'); rows = []
    for m, d in P.groupby('model'):
        u = U[U.model == m]; assert set(d.file) == train <= set(block) and not d.file.duplicated().any() and len(u) == 5 and (u.scored_with_field_link == 0).all(), (m, 'incomplete or linked')
        ok = d.pred == d.true; lo, hi = interval(ok, d.file.map(block)); rec = 100 * ok.groupby(d.true).mean()
        rows.append(dict(model=m, accuracy=100 * ok.mean(), low=lo, high=hi, errors=int((~ok).sum()), sd_folds=100 * u.acc.std(ddof=1), min_fold=100 * u.acc.min(), last_epoch=100 * np.average(u.acc_last, weights=u.n_score), inner_accuracy=100 * u.inner_acc.mean(),
                         **{f'recall_{c}': v for c, v in enumerate(rec)}, configurations=' '.join(f'{a:g}/{b}' for a, b in zip(u.lr, u.batch))))
    E = pd.DataFrame(rows).sort_values('accuracy', ascending=False); E.to_csv(f'{O}/nested_accuracy.csv', index=False, float_format='%.4f'); print(E.round(2).to_string(index=False))
F = sorted(glob.glob(f'{S}/e5/*/seed*/test_predictions.csv'))
if F:
    K = pd.read_csv(L); pairs = pd.concat([K[['a', 'b']], K[['b', 'a']].set_axis(['a', 'b'], axis=1)]); linked = set(pairs[pairs.b.isin(train)].a); rows = []
    for f in F:
        d = pd.read_csv(f); assert len(d) == 325 and not set(d.file) & train; ok = d.pred == d.true; free = ~d.file.isin(linked); assert free.sum() == 205, int(free.sum()); lo, hi = interval(ok, d.file.map(tg))
        rows.append(dict(model=f.split('/')[-3], seed=int(f.split('/')[-2][4:]), accuracy=100 * ok.mean(), low=lo, high=hi, errors=int((~ok).sum()), accuracy_without_link=100 * ok[free].mean(), images_without_link=int(free.sum())))
    E = pd.DataFrame(rows); E.to_csv(f'{O}/full_data_by_run.csv', index=False, float_format='%.4f'); print(f'{len(E)} of 24 runs'); print(E.round(2).to_string(index=False))
    M = E.groupby('model')[['accuracy', 'accuracy_without_link']].agg(['mean', 'std']); M.columns = ['_'.join(c) for c in M.columns]; M.to_csv(f'{O}/full_data_by_model.csv', float_format='%.4f'); print(M.round(2).to_string())
