"""C7. Compact copies of the results of the fine-tuned networks: one row per image and one column per finished run, instead of one row per prediction with its probabilities.
  split_rule_runs.csv, split_rule_predictions.csv    E2 and E4: columns model|view|training fraction|split rule; the values are the predicted classes (0 Benign, 1 Pre-B, 2 Pro-B, 3 early Pre-B)
  nested_inner.csv, nested_outer.csv, nested_predictions.csv    E1, if its networks are complete
  full_data_runs.csv, full_data_predictions.csv, full_data_split.csv    E5: one row per run, the predicted class of the 325 test images, and the side of the 2,877 training images for each seed
Of E1, E2 and E4, only runs that scored the 2,877 images are written. Usage: python c7_pack_runs.py <folder with the results of the workstation> <output folder>"""
import glob, json, os, sys
import pandas as pd
S, O = sys.argv[1:3]; os.makedirs(O, exist_ok=True)


def wide(P, cols, out):
    assert not P.duplicated(cols + ['file']).any(); n = P.groupby(cols).file.transform('nunique'); left = P[n < 2877][cols].drop_duplicates(); P = P[n == 2877]; t = P.drop_duplicates('file').set_index('file').true
    W = P.assign(run=P[cols].astype(str).agg('|'.join, axis=1)).pivot(index='file', columns='run', values='pred'); assert len(W) == 2877 and not W.isna().any().any(); W.insert(0, 'true', t); W.astype(int).to_csv(out); print(os.path.basename(out), W.shape[1] - 1, 'runs; incomplete, left out:', ['|'.join(map(str, r)) for r in left.itertuples(index=False)] or 'none'); return set(W.columns) - {'true'}


K = ['model', 'view', 'ratio', 'arm']; done = wide(pd.read_csv(f'{S}/control_predictions.csv'), K, f'{O}/split_rule_predictions.csv'); R = pd.read_csv(f'{S}/control_runs.csv'); R[R[K].astype(str).agg('|'.join, axis=1).isin(done)].to_csv(f'{O}/split_rule_runs.csv', index=False)
if os.path.exists(f'{S}/nested_predictions.csv'):
    N = pd.read_csv(f'{S}/nested_predictions.csv')
    if N.groupby('model').file.nunique().eq(2877).sum() == 8: wide(N, ['model'], f'{O}/nested_predictions.csv'); [pd.read_csv(f'{S}/{f}').to_csv(f'{O}/{f}', index=False) for f in ('nested_inner.csv', 'nested_outer.csv')]
    else: print('E1 is not complete: not packed')
L = sorted(glob.glob(f'{S}/e5/*/seed*/lock.json'))
if len(L) == 24:
    rows, W, side = [], {}, {}; name = lambda p: '/'.join(p.split('/')[-2:])
    for f in L:
        l, t, d = json.load(open(f)), json.load(open(f'{os.path.dirname(f)}/test_result.json')), pd.read_csv(f'{os.path.dirname(f)}/test_predictions.csv').set_index('file'); assert len(d) == 325 == t['n'] and int((d.pred == d.true).sum()) == t['n_correct'] and l['ratio'] == 1.0
        rows.append({k: l[k] for k in ('model', 'seed', 'ratio', 'lr', 'batch', 'epochs', 'n_train', 'n_val', 'best_epoch', 'best_val_acc', 'best_val_loss')} | {k: t[k] for k in ('test_acc', 'n_correct', 'mcc', 'train_seconds')} | dict(checkpoint_sha256=l['checkpoint_sha256'])); W.setdefault('true', d.true); W[f"{l['model']}|{l['seed']}"] = d.pred.loc[W['true'].index]
        s = pd.Series({name(p): v for v, k in (('train', 'train_files'), ('validation', 'val_files')) for p in l[k]}); assert len(s) == 2877 and s.sort_index().equals(side.setdefault(l['seed'], s.sort_index())), 'the architectures do not share the split'
    pd.DataFrame(rows).to_csv(f'{O}/full_data_runs.csv', index=False); pd.DataFrame(W).astype(int).to_csv(f'{O}/full_data_predictions.csv'); pd.DataFrame({f'seed_{k}': v for k, v in side.items()}).rename_axis('file').to_csv(f'{O}/full_data_split.csv'); print('E5:', len(rows), 'runs')
else: print('E5 is not complete: not packed')
