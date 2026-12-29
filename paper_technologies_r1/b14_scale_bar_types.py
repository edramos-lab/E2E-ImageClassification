"""B14. The burned-in scale bar of every image: which type, and does the type follow the class?

Three types occur, and eight exceptions (seen at the 224 x 224 input size of the networks, lower right corner):
    black100   thin black bar with "100 pixel" in a white box
    red100     red bar with "100 pixel" drawn on the image, no box
    black200   large black bar with "200 pixel" in a white box, cut by the image border
    other      eight images: seven Pro-B images with a small black bar "200 pixel" in the white box, one Pre-B image with a small label
Rule: comparison with the median image of each type (the white boxes are opaque; the red text is drawn on the image and is found by correlation). See the printed separation and the montage.

Usage: python b14_scale_bar_types.py --x224 x224.npy --index image_index.csv --groups groups_all.json --test File_S1_test_files.txt --original original_test_322.txt --out <dir> [--montage m.png]
"""
import argparse, json, os
import cv2, numpy as np, pandas as pd

ap = argparse.ArgumentParser()
for x in ('x224', 'index', 'groups', 'test', 'original', 'out'): ap.add_argument('--' + x, required=True)
ap.add_argument('--montage'); a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
T = pd.read_csv(a.index); X = np.load(a.x224, mmap_mode='r'); K = np.stack([X[i][188:, 180:] for i in range(len(T))]).astype(np.int16); R, G, B = K[..., 0], K[..., 1], K[..., 2]
dark = (K.max(3) < 110); red = (R - np.maximum(G, B) > 45)                                     # bar pixels are nearly black, or clearly red
W = {'black200': dark[:, 24:29, 18:44].mean(2).max(1), 'red100': red[:, 26:30, 16:39].mean(2).max(1), 'black100': ((abs(K.max(3)[:, 26, 16:35] - 176) < 12) & (K.min(3)[:, 28, 16:35] > 245)).mean(1)}      # thin bar: gray at this size, on the white of its box
S = pd.DataFrame(W); t = np.where(S.red100 > .5, 'red100', np.where(S.black200 > .8, 'black200', np.where(S.black100 > .8, 'black100', 'none'))); T['bar'] = t; T['cls'] = T.file.str.split('/').str[0]
T0 = {k: np.median(K[t == k], 0) for k in ('black100', 'red100', 'black200')}; print('first pass (strict colour rule):', pd.Series(t).value_counts().to_dict())
# second pass for all images: the white boxes are opaque, so an image of that type equals the template inside the box; the red text is drawn on the image and is found by correlation of its redness
box = {'black100': np.s_[19:28, 16:36], 'black200': np.s_[10:32, 17:44]}; d = {k: np.abs(K[(slice(None),) + b] - T0[k][b]).mean((1, 2, 3)) for k, b in box.items()}
rd = lambda v: v[..., 0] - v[..., 1:3].mean(-1); q = np.s_[20:31, 14:41]; z = rd(K.astype(float))[(slice(None),) + q].reshape(len(K), -1); w = rd(T0['red100'])[q].ravel(); z = z - z.mean(1, keepdims=True); w = w - w.mean(); cor = z @ w / (np.linalg.norm(z, axis=1) * np.linalg.norm(w) + 1e-9)
t = np.where(cor > .6, 'red100', np.where(d['black200'] < 12, 'black200', np.where(d['black100'] < 5, 'black100', 'other'))); T['bar'] = t
print('separation: difference from the template of the assigned box type, 50/99/100th percentile, and the smallest value among the other images')
for k in box: print(' ', k, np.percentile(d[k][t == k], [50, 99, 100]).round(1), '|', d[k][t != k].min().round(1))
print('  red100 correlation, 0/1/50th percentile', np.percentile(cor[t == 'red100'], [0, 1, 50]).round(2), '| largest among the other images', cor[t != 'red100'].max().round(2)); print('other bars:', T.file[t == 'other'].tolist())
for k in ('black100', 'red100', 'black200'): np.save(f'{a.out}/median_{k}.npy', np.median(K[t == k], 0).astype(np.uint8))
g = json.load(open(a.groups)); T['kept'] = T.file.isin(g); te = {l.strip() for l in open(a.test) if l.strip()}; old = {l.strip() for l in open(a.original) if l.strip()}; T['split'] = np.where(~T.kept, 'dropped', np.where(T.file.isin(te), 'test', 'train')); T[['file', 'cls', 'bar', 'split']].to_csv(f'{a.out}/scale_bar_types.csv', index=False)
O = ['Benign', '[Malignant] early Pre-B', '[Malignant] Pre-B', '[Malignant] Pro-B']; U = T[T.kept]
for nm, d in (('all 3,202 images', U), ('training', U[U.split == 'train']), ('test', U[U.split == 'test'])): print('\n' + nm); print(pd.crosstab(d.cls, d.bar).loc[O].to_string())
tr, ts = U[U.split == 'train'], U[U.split == 'test']; m = tr.groupby('bar').cls.agg(lambda s: s.value_counts().index[0]); p = ts.bar.map(m); print('\nrule learned on the training images (most frequent class of each bar type):', m.to_dict()); print(f"accuracy of the bar type alone on the 325 test images: {100 * (p == ts.cls).mean():.1f}% (largest class {100 * ts.cls.value_counts(normalize=True).max():.1f}%); balanced {100 * np.mean([(p[ts.cls == c] == c).mean() for c in O]):.1f}%")
if a.montage:
    r = np.random.default_rng(1); rows = [np.concatenate([np.pad(cv2.resize(X[j][188:, 180:], None, fx=3, fy=3, interpolation=cv2.INTER_NEAREST), ((2, 2), (2, 2), (0, 0))) for j in r.choice(np.where((T.bar == k) & (T.cls == c))[0], 11)], 1) for k in ('black100', 'red100', 'black200') for c in O if ((T.bar == k) & (T.cls == c)).any()]; cv2.imwrite(a.montage, cv2.cvtColor(np.concatenate(rows), cv2.COLOR_RGB2BGR))
