"""B24. How much of the cost of holding out capture blocks comes from one block. NOT PLANNED: written after E2 had been read (PROTOCOL.md, amendments 13 and 14).
For E2 (split rules), E4 (views), E1 (nested cross-validation) and the classifiers on fixed features of b11, the accuracy over the 2,877 images is repeated for the block with most errors in E2 and for all the other
images. Descriptive, without p values, because the block was chosen after seeing the errors. The same table says how that block looks: number and area of the leukocytes along the order of capture (all 3,202 images).
  errors_by_block.csv    errors of each block when it is held out, by source (b11: mean of its five assignments)
  one_block.csv          accuracy on all the images, on the block and on the others, for each source, model, view, fraction and rule
  cost.csv               accuracy(image) - accuracy(rule) on all the images, on the block and on the others
  answers.csv            what the networks of E2 answer for the images of the block, by rule
  holm_networks.csv      p values of b21, corrected over the networks for each rule and fraction (amendment 14)
  look.csv, look.json    leukocytes by stretch of the capture order; the cut inside the series is the single change point of the leukocyte area (least squares)
Usage: python b24_one_block.py <folder with control_predictions.csv [and nested_predictions.csv]> <blocks.json> <groups_train.json> <b11 folder> <b21 folder> <x224.npy> <image_index.csv> <output folder>"""
import json, os, re, sys
import cv2, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from a1_test_statistics import holm
from cellmask import cell_mask, nucleus
S, B, G, F, D21, XN, IX, O = sys.argv[1:9]; os.makedirs(O, exist_ok=True); block = json.load(open(B)); g = json.load(open(G)); train = set(g['keys']); assert len(train) == 2877 and train <= set(block); CN = ['Benign', '[Malignant] Pre-B', '[Malignant] Pro-B', '[Malignant] early Pre-B']
P = pd.read_csv(f'{S}/control_predictions.csv'); P['source'] = np.where(P['view'] == 'full', 'E2', 'E4'); n = P.groupby(['model', 'view', 'ratio', 'arm']).file.transform('nunique'); left = P[n < 2877].groupby(['model', 'view', 'ratio', 'arm']).size(); P = P[n == 2877]; print('incomplete arms, left out:', [f'{i} ({v})' for i, v in left.items()] or 'none')
P = P.assign(ok=P.pred == P.true, seed=P.seed.astype(int))[['source', 'model', 'view', 'ratio', 'arm', 'seed', 'file', 'true', 'pred', 'ok']]
if os.path.exists(f'{S}/nested_predictions.csv'):
    N = pd.read_csv(f'{S}/nested_predictions.csv'); full = N.groupby('model').file.nunique(); N = N[N.model.map(full) == 2877]; print('E1, networks with the five outer folds:', sorted(N.model.unique())); P = pd.concat([P, N.assign(source='E1', view='full', ratio=1.0, arm='blocks', seed=42, ok=N.pred == N.true)[P.columns]], ignore_index=True)
named = {'background colour', 'nuclear colour', 'nuclear morphology'}; done = set()
for tag in ('', '_deep'):
    Z = np.load(f'{F}/split_rules_predictions{tag}.npz'); keys, y = Z['keys'].astype(str), Z['y']
    for k in Z.files:
        if '|' not in k or k in done: continue
        done.add(k); f, r, s = k.split('|'); P = pd.concat([P, pd.DataFrame(dict(source='named features' if f in named else 'fixed features', model=f, view='full', ratio=1.0, arm=r, seed=int(s), file=keys, true=y, pred=Z[k], ok=Z[k] == y))], ignore_index=True)
assert not P.duplicated(['source', 'model', 'view', 'ratio', 'arm', 'seed', 'file']).any(); P['block'] = P.file.map(block); held = P[(P.arm == 'blocks') & (P['view'] == 'full')]
E = held.assign(e=~held.ok).groupby(['source', 'model', 'seed', 'block']).e.sum().groupby(['source', 'model', 'block']).mean().groupby(['source', 'block']).sum().unstack('source').fillna(0); E['images'] = pd.Series({f: block[f] for f in train}).value_counts(); E = E.sort_values('E2', ascending=False); W = E.index[0]
print(f"\nblock with most errors of E2: {W}, {int(E.images[W])} images"); sh = 100 * E.drop(columns='images') / E.drop(columns='images').sum(); print('share of the errors of each source in that block (%):', sh.loc[W].round(1).to_dict()); print('next blocks:'); print(E.iloc[1:7].round(1).to_string()); E.round(2).to_csv(f'{O}/errors_by_block.csv')

P['part'] = np.where(P.block == W, 'block', 'others'); K = ['source', 'model', 'view', 'ratio', 'arm']; q = P.groupby(K + ['seed', 'part']).ok.agg(['mean', 'size', 'sum']).unstack('part'); a = P.groupby(K + ['seed']).ok.agg(['mean', 'size', 'sum'])
T = pd.DataFrame(dict(all=100 * a['mean'], block=100 * q['mean']['block'], others=100 * q['mean']['others'], errors=a['size'] - a['sum'], errors_block=q['size']['block'] - q['sum']['block'], errors_others=q['size']['others'] - q['sum']['others'], n_block=q['size']['block'], n_others=q['size']['others'])); assert (T.n_block + T.n_others == 2877).all() and T.n_block.nunique() == 1
T = T.groupby(K).mean().reset_index(); T['share_block'] = 100 * T.errors_block / T.errors; T.round(3).to_csv(f'{O}/one_block.csv', index=False)
chk = pd.read_csv(f'{D21}/finetuned_accuracy.csv').merge(T[T.source.isin(['E2', 'E4'])], on=['model', 'view', 'ratio', 'arm']); assert len(chk) == (T.source.isin(['E2', 'E4'])).sum() and (chk.accuracy - chk['all']).abs().max() < 1e-3 and (chk.errors_x == chk.errors_y).all(), 'the totals do not match those of b21'
C = []
for key, d in T[T['view'] == 'full'].groupby(['source', 'model', 'ratio']):
    d = d.set_index('arm')
    for r in ('grouped', 'field', 'blocks'):
        if 'image' in d.index and r in d.index: C.append(dict(zip(['source', 'model', 'ratio'], key)) | dict(rule=r) | {c: d[c]['image'] - d[c][r] for c in ('all', 'block', 'others')} | dict(error_ratio=d.errors[r] / d.errors['image'], error_ratio_others=d.errors_others[r] / d.errors_others['image']))
C = pd.DataFrame(C); C.round(3).to_csv(f'{O}/cost.csv', index=False); pd.set_option('display.width', 220)
print('\nACCURACY (%) on all the images, on the block and on the others'); print(T[(T.ratio == 1.0)].drop(columns=['n_block', 'n_others', 'ratio']).round(1).to_string(index=False)); print('\nCOST of the rule: accuracy(image) - accuracy(rule), points'); print(C.round(2).to_string(index=False))
A = P[(P.source == 'E2') & (P.ratio == 1.0) & (P.block == W)].groupby(['arm', 'model', 'pred']).size().unstack(fill_value=0).rename(columns=dict(enumerate(CN))); A.to_csv(f'{O}/answers.csv'); print('\nanswers for the images of the block, eight networks together:'); print(A.groupby('arm').sum().to_string())
H = pd.read_csv(f'{D21}/finetuned_differences.csv'); H['p_holm_networks'] = H.groupby(['family', 'first', 'second', 'ratio']).p.transform(lambda v: holm(v.to_numpy())); H.to_csv(f'{O}/holm_networks.csv', index=False, float_format='%.5g'); w = H[(H.p_holm < .05) | (H.p_holm_networks < .05)]; print('\nsignificant under at least one correction (p_holm: over the rules within a network; p_holm_networks: over the networks):'); print(w[['model', 'second', 'ratio', 'difference', 'p', 'p_holm', 'p_holm_networks']].round(4).to_string(index=False))

# how the block looks, all 3,202 images
X = np.load(XN, mmap_mode='r'); pos = {f: i for i, f in enumerate(pd.read_csv(IX).file)}; num = lambda f: int(re.search(r'(\d+)', f.split('/')[-1]).group(1)); rows = []
for f in block:
    im = np.asarray(X[pos[f]]); rows.append(dict(file=f, cls=f.split('/')[0], block=block[f], series=block[f].rsplit('|', 1)[0], number=num(f), training=f in train, leukocytes=cv2.connectedComponents(nucleus(im), connectivity=8)[0] - 1, area=100 * float(cell_mask(im, 4).mean())))
V = pd.DataFrame(rows); s = V[V.series == W.rsplit('|', 1)[0]].sort_values('number').reset_index(drop=True); v = s.area.to_numpy(); sse = [((v[:i] - v[:i].mean()) ** 2).sum() + ((v[i:] - v[i:].mean()) ** 2).sum() for i in range(1, len(v))]; i = int(np.argmin(sse)) + 1; lo, hi = int(s.number[i - 1]), int(s.number[i])
V['stretch'] = np.where(V.series == W.rsplit('|', 1)[0], np.where(V.number <= lo, f'series of the block, up to {lo}', f'series of the block, from {hi}'), V.cls + np.where(V.cls == W.split('|')[0], ', other series', '')); L = V.groupby('stretch').agg(images=('file', 'size'), training=('training', 'sum'), leukocytes=('leukocytes', 'median'), leukocytes_q1=('leukocytes', lambda v: v.quantile(.25)), leukocytes_q3=('leukocytes', lambda v: v.quantile(.75)), area=('area', 'median'), area_q1=('area', lambda v: v.quantile(.25)), area_q3=('area', lambda v: v.quantile(.75))); L.round(2).to_csv(f'{O}/look.csv')
first = V[(V.block == W)]; J = dict(block=W, images=int((V.block == W).sum()), training_images=int(((V.block == W) & V.training).sum()), first_number=int(first.number.min()), last_number=int(first.number.max()), last_before_change=lo, first_after_change=hi, training_images_before_change=int(((V.block == W) & V.training & (V.number <= lo)).sum()), variance_explained_by_change=float(1 - min(sse) / ((v - v.mean()) ** 2).sum())); json.dump(J, open(f'{O}/look.json', 'w'), indent=1); print('\nchange point of the leukocyte area in the series:', J); print(L.round(1).to_string())
