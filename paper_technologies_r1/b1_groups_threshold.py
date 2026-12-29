"""B1. Identity groups counted directly, and sensitivity to the pHash threshold.

Gate: with threshold 6 and seed 42 the procedure of prepare_dataset.py must give 2,047 groups and exactly the 325 test files of File S1.
Then (1) the identity group of every test image is written for the group-level statistics (a1 --groups);
(2) for thresholds 0-40 of 256 bits: groups in the data set, test images with a training image within the threshold, test images whose group
would be joined to a training group, and the accuracy of the 24 locked models without those test images;
(3) near-duplicates across classes, which the within-class rule of the split cannot see.

Usage: python b1_groups_threshold.py --index image_index.csv --test test_files.txt --runs <runs> --out <dir>
"""
import argparse, collections, json, os, random, re
import numpy as np, pandas as pd

M = {'efficientvit_b0': 'EfficientViT-B0', 'efficientnet_b0': 'EfficientNet-B0', 'convnextv2_tiny': 'ConvNeXt V2-Tiny', 'xception41': 'Xception41',
     'swin_tiny_patch4_window7_224': 'Swin-Tiny', 'nextvit_base': 'NextViT-Base', 'inception_v4': 'Inception-v4', 'deit3_base_patch16_224': 'DeiT-III-Base/16'}
ap = argparse.ArgumentParser()
for x in ('index', 'test', 'runs', 'out'): ap.add_argument('--' + x, required=True)
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)


def base_id(fname):                                                     # prepare_dataset.py, unchanged
    name = fname.rsplit('.', 1)[0]; prev = None
    while prev != name:
        prev = name; name = re.sub(r"\s\(\d+\)$", "", name); name = re.sub(r"\s-\s*copy(\s\(\d+\))?$", "", name, flags=re.IGNORECASE)
    return name


class UF:
    def __init__(self, n): self.parent = list(range(n))
    def find(self, x):
        while self.parent[x] != x: self.parent[x] = self.parent[self.parent[x]]; x = self.parent[x]
        return x
    def union(self, x, y):
        rx, ry = self.find(x), self.find(y)
        if rx != ry: self.parent[rx] = ry


T = pd.read_csv(a.index); bits = np.array([[int(c, 16) >> s & 1 for c in h for s in (3, 2, 1, 0)] for h in T.phash16], np.int16)
assert bits.shape == (3242, 256)
D = (256 - (2 * bits - 1) @ (2 * bits - 1).T) // 2                                                   # Hamming distances (integer product)
files = T.file.to_numpy(); cls = T['class'].to_numpy(); classes = sorted(set(cls))
test = [l.strip() for l in open(a.test) if l.strip()]
test = [t.replace('test/', '', 1) if t.startswith('test/') else t for t in test]; is_test = np.isin(files, test)
print('test files listed:', len(test), '| found in the raw data:', int(is_test.sum()))


def groups_at(thr):
    """union-find of prepare_dataset.py per class; returns {class: (indices, UF)}"""
    out = {}
    for c in classes:
        ix = np.where(cls == c)[0]; uf = UF(len(ix)); by = collections.defaultdict(list); bm = collections.defaultdict(list)
        for k, i in enumerate(ix): by[base_id(files[i].split('/', 1)[1])].append(k)
        for v in by.values():
            for k in v[1:]: uf.union(v[0], k)
        for k, i in enumerate(ix): bm[T.md5[i]].append(k)
        for v in bm.values():
            for k in v[1:]: uf.union(v[0], k)
        d = D[np.ix_(ix, ix)]
        for i, j in zip(*np.where(np.triu(d <= thr, 1))):                 # lexicographic order, as in the original double loop
            if uf.find(i) != uf.find(j): uf.union(int(i), int(j))
        out[c] = (ix, uf)
    return out


def labels(g):
    lab = np.empty(len(files), object)
    for c, (ix, uf) in g.items():
        for k, i in enumerate(ix): lab[i] = f'{c}/{uf.find(k)}'
    return lab


# ---------- gate: same groups, same split
g6 = groups_at(6); lab6 = labels(g6); n6 = {c: len(set(lab6[cls == c])) for c in classes}
random.seed(42); mine, dropped = [], []
for c in classes:
    ix, uf = g6[c]; grp = collections.defaultdict(list)
    for k in range(len(ix)): grp[uf.find(k)].append(k)
    keep = set()
    for v in grp.values():
        seen = {}
        for k in v: seen.setdefault(T.md5[ix[k]], k)
        keep |= set(seen.values())
    ids = list(grp); random.shuffle(ids); target = max(1, int(round(len(ix) * .10))); n = 0
    for gid in ids:
        if n >= target: break
        m = [k for k in grp[gid] if k in keep]
        if m: mine += [files[ix[k]] for k in m]; n += len(m)
    dropped += [files[ix[k]] for k in range(len(ix)) if k not in keep]
print('GATE groups at threshold 6:', sum(n6.values()), n6, '| exact copies dropped:', len(dropped), '| test files reproduced:', sorted(mine) == sorted(test))
assert sum(n6.values()) == 2047 and sorted(mine) == sorted(test)

kept = ~np.isin(files, dropped); is_train = kept & ~is_test
print('unique images', int(kept.sum()), '| train', int(is_train.sum()), '| test', int(is_test.sum()))
tg = {f: lab6[i] for i, f in enumerate(files) if is_test[i]}
print('IDENTITY GROUPS among the test images, counted directly:', len(set(tg.values())), '| in training:', len(set(lab6[is_train])), '| shared:', len(set(lab6[is_train]) & set(lab6[is_test])))
json.dump(tg, open(f'{a.out}/test_identity_groups.json', 'w'), indent=0)
name = np.array([f"{c}/{base_id(f.split('/', 1)[1])}" for f, c in zip(files, cls)])
print('file-name groups among the test images:', len(set(name[is_test]))); r = collections.defaultdict(set)
for i in np.where(is_test)[0]: r[lab6[i]].add(name[i])
print('test identity groups that join several file names:', {k: sorted(v) for k, v in r.items() if len(v) > 1})

# ---------- accuracy of the locked models without affected images
P = {(m, s): pd.read_csv(f'{a.runs}/{m}/seed{s}/test_predictions.csv').set_index('file') for m in M for s in (42, 43, 44)}
ti = np.where(is_test)[0]; tr = np.where(is_train)[0]
ok = {k: (p.pred == p.true).reindex(files[ti]).to_numpy(bool) for k, p in P.items()}
same = cls[ti][:, None] == cls[tr][None]; Dtt = D[np.ix_(ti, tr)]
dmin_same = np.where(same, Dtt, 999).min(1); dmin_any = Dtt.min(1)
print('\nHamming distance (of 256) from each test image to its nearest training image of the same class: min', dmin_same.min(), '| percentiles 1/5/25/50:', np.percentile(dmin_same, [1, 5, 25, 50]).round(0).tolist())
rows = []
for t in (0, 2, 4, 6, 8, 10, 12, 16, 20, 24, 28, 32, 40):
    lab = labels(groups_at(t)); trg = set(lab[is_train]); near = dmin_same <= t; joined = np.array([lab[i] in trg for i in ti]); keepi = ~joined
    acc = {M[m]: 100 * np.mean([ok[(m, s)][keepi].mean() for s in (42, 43, 44)]) for m in M}
    rows.append(dict(threshold=t, groups_total=len(set(lab)), groups_test=len(set(lab[is_test])), groups_train=len(trg), test_with_train_neighbour=int(near.sum()), test_joined_to_training_group=int(joined.sum()),
                     test_images_left=int(keepi.sum()), **acc))
R = pd.DataFrame(rows); R.round(3).to_csv(f'{a.out}/phash_threshold_sweep.csv', index=False); print('\nThreshold sweep (accuracy: mean of the three locked seeds on the remaining test images)'); print(R.round(2).to_string(index=False))
base = R[R.threshold == 6].iloc[0]; print('largest change of any model against threshold 6 (points):', {int(q.threshold): round(max(abs(q[m] - base[m]) for m in M.values()), 2) for _, q in R.iterrows()})

# ---------- across classes
iu = np.triu_indices(len(files), 1); x = (cls[iu[0]] != cls[iu[1]]) & kept[iu[0]] & kept[iu[1]]; dx = D[iu][x]
print('\nNear-duplicates with different labels: pairs within 6 bits:', int((dx <= 6).sum()), '| within 12:', int((dx <= 12).sum()), '| within 20:', int((dx <= 20).sum()), '| smallest distance', int(dx.min()))
s = (cls[iu[0]] == cls[iu[1]]) & kept[iu[0]] & kept[iu[1]] & (name[iu[0]] != name[iu[1]]); ds = D[iu][s]
print('Pairs of the same class with different file names: within 6 bits', int((ds <= 6).sum()), '| 7-12', int(((ds > 6) & (ds <= 12)).sum()), '| 13-20', int(((ds > 12) & (ds <= 20)).sum()), '| 21-32', int(((ds > 20) & (ds <= 32)).sum()))
md = collections.defaultdict(set)
for f, c, h in zip(files, cls, T.md5): md[h].add(c)
print('identical files filed under two classes:', sum(len(v) > 1 for v in md.values()))
