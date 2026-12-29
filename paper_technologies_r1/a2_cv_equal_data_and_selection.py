"""A2. Two readings of the existing 960-fold grid and its two extra
fold assignments. No model is trained here and the 325 test images are not used: every fold comes from the 2,877 training images.

(1) Equal training data, identical partitions: accuracy of the eight architectures at each fraction r, on the same folds.
    best-epoch accuracy (as in the paper, optimistic) and last-epoch accuracy (no epoch is chosen on the evaluation fold).
(2) Selection-corrected estimate: for each fold k of assignment 0, the (lr, batch) pair is chosen on the OTHER four folds and the
    last-epoch accuracy of that pair is read on fold k.
    This is NOT nested cross-validation: the models that vote for the configuration were trained on data that include fold k,
    and the learning-rate scheduler of every run saw the validation loss of its own fold.

Usage: python a2_cv_equal_data_and_selection.py --cv <folder with cv_seed0..2.csv and selection.json> --out <dir>
"""
import argparse, json, os
import numpy as np, pandas as pd

M = {'efficientvit_b0': 'EfficientViT-B0', 'efficientnet_b0': 'EfficientNet-B0', 'xception41': 'Xception41', 'swin_tiny_patch4_window7_224': 'Swin-Tiny',
     'convnextv2_tiny': 'ConvNeXt V2-Tiny', 'inception_v4': 'Inception-v4', 'nextvit_base': 'NextViT-Base', 'deit3_base_patch16_224': 'DeiT-III-Base/16'}

ap = argparse.ArgumentParser(); ap.add_argument('--cv', required=True); ap.add_argument('--out', required=True); a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
D = pd.concat([pd.read_csv(f'{a.cv}/cv_seed{s}.csv') for s in (0, 1, 2)], ignore_index=True)
cfg = json.load(open(f'{a.cv}/selection.json'))['config']
S = pd.concat([D[(D.model == m) & np.isclose(D.lr, c['lr']) & (D.batch == c['batch'])] for m, c in cfg.items()])

# folds must be the same images for every architecture: same sizes and same number of groups in each (assignment, ratio, fold)
key = ['cv_seed', 'ratio', 'fold']
same = S.groupby(key)[['n_train', 'n_val', 'groups_train', 'groups_val']].nunique().max().max()
assert same == 1 and (S.groupby(['model', 'ratio']).size() == 15).all()
print('identical fold sizes for the eight architectures: yes; 15 folds per architecture and ratio')

# ---------- (1) equal data
rows = []
for (m, r), g in S.groupby(['model', 'ratio']):
    f = g.groupby('cv_seed')
    rows.append(dict(model=M[m], ratio=r, folds=len(g), n_train_mean=g.n_train.mean(),
                     best_mean=100 * f.best_val_acc.mean().mean(), best_sd=100 * f.best_val_acc.std(ddof=1).mean(),
                     last_mean=100 * f.val_acc_last.mean().mean(), last_sd=100 * f.val_acc_last.std(ddof=1).mean(), last_min=100 * g.val_acc_last.min()))
E = pd.DataFrame(rows); E.round(3).to_csv(f'{a.out}/equal_data_cv.csv', index=False)
order = list(M.values())
for col in ('best_mean', 'last_mean', 'last_sd'):
    print(f'\n{col} by fraction of the training set'); print(E.pivot(index='model', columns='ratio', values=col).loc[order].round(2).to_string())
print('\nspread between best and worst architecture (points), last epoch:',
      E.groupby('ratio').last_mean.agg(lambda v: round(v.max() - v.min(), 2)).to_dict())
print('mean training images per fold:', E.groupby('ratio').n_train_mean.mean().round(0).to_dict())

# ---------- (2) leave-one-fold-out selection, assignment 0
Z = D[D.cv_seed == 0]; out = []
for m in M:
    for r in sorted(Z.ratio.unique()):
        g = Z[(Z.model == m) & (Z.ratio == r)]
        last = g.pivot_table(index=['lr', 'batch'], columns='fold', values='val_acc_last'); best = g.pivot_table(index=['lr', 'batch'], columns='fold', values='best_val_acc')
        nval = g.drop_duplicates('fold').set_index('fold').n_val
        assert last.shape == (6, 5)
        acc, picks = [], []
        for k in last.columns:
            c = last.drop(columns=k).mean(axis=1).sort_values(ascending=False, kind='stable').index[0]
            picks.append(c); acc.append(last.loc[c, k])
        acc = np.array(acc); nv = nval.loc[last.columns].to_numpy()
        naive = best.mean(axis=1).max()
        out.append(dict(model=M[m], ratio=r, corrected_images=100 * (acc * nv).sum() / nv.sum(), corrected_fold_mean=100 * acc.mean(), corrected_fold_sd=100 * acc.std(ddof=1),
                        errors=int(round(((1 - acc) * nv).sum())), n_images=int(nv.sum()), naive_best_epoch_best_config=100 * naive,
                        optimism=100 * (naive - acc.mean()), distinct_configs=len(set(picks)), picks='; '.join(f'{c[0]:g}/{int(c[1])}' for c in picks)))
L = pd.DataFrame(out); L.round(3).to_csv(f'{a.out}/selection_corrected_cv.csv', index=False)
print('\nSelection-corrected estimate at r = 1.0 (all 2,877 training images, assignment 0)')
print(L[L.ratio == 1.0][['model', 'corrected_images', 'corrected_fold_mean', 'corrected_fold_sd', 'errors', 'n_images', 'naive_best_epoch_best_config', 'optimism', 'distinct_configs', 'picks']].round(2).to_string(index=False))
print('\nSelection-corrected estimate at r = 0.10'); print(L[L.ratio == 0.1][['model', 'corrected_images', 'corrected_fold_mean', 'corrected_fold_sd', 'naive_best_epoch_best_config', 'optimism']].round(2).to_string(index=False))
print('\nmean optimism by ratio (points):', L.groupby('ratio').optimism.mean().round(2).to_dict())
