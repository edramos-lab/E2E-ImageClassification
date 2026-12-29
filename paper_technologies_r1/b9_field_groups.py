"""B9. What the field links of b8 say about the two splits, the file names and the locked models.

A field link is a pair of images of the same class joined by an almost pure translation (scale 0.95-1.05, rotation up to 3 degrees: the movement of a microscope stage) with
more inliers than any pair of images of different classes. Outputs:
  field_links.csv           the links, with the shift and the inliers
  field_groups.json         {file: group}: images joined by a field link or by a perceptual hash within 6 bits (content only; the file name is not used)
  blocks.json               {file: block}: contiguous blocks of the capture sequence, 5 per name series, cut where the fewest field links cross. Some smears were photographed again
                            later in the sequence, so a block must be used together with field_links.csv: images linked to a scored image leave the training side
  overlap_by_split.csv      test images that share a field with a training image, for the original split (322) and the corrected split (325), by class
  exposure_by_run.csv       for each locked run, the test images that share a field with ITS training or validation images, and the accuracy with and without them
  field_summary.json
Usage: python b9_field_groups.py --b8 <dir> --index image_index.csv --groups groups_all.json --names names.csv --test File_S1_test_files.txt --original original_test_322.txt --runs <runs> --out <dir>
"""
import argparse, glob, json, os
import numpy as np, pandas as pd

ap = argparse.ArgumentParser()
for x in ('b8', 'index', 'groups', 'names', 'test', 'original', 'runs', 'out'): ap.add_argument('--' + x, required=True)
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True); CN = ['Benign', '[Malignant] Pre-B', '[Malignant] Pro-B', '[Malignant] early Pre-B']; J = {}
G = json.load(open(a.groups)); T = pd.read_csv(a.index); cls = dict(zip(T.file, T['class'])); rd = lambda k: pd.concat([pd.read_csv(f) for f in glob.glob(f'{a.b8}/links_{k}_*.csv')], ignore_index=True); W, N = rd('within'), rd('negative')
npairs = {k: sum(json.load(open(f))['pairs'] for f in glob.glob(f'{a.b8}/links_{k}_*.json')) for k in ('within', 'negative')}; n = pd.Series([cls[f] for f in G]).value_counts(); assert npairs['within'] == int((n * (n - 1) // 2).sum()), npairs
geo = lambda D: D[D.scale.between(.95, 1.05) & (D.rotation.abs() <= 3)]; NG, WG = geo(N), geo(W); thr = max(int(NG.inliers.max()), int(N.inliers.max())) + 1; L = WG[WG.inliers >= thr].reset_index(drop=True); J.update(pairs_within=npairs['within'], pairs_negative=npairs['negative'], largest_negative=int(N.inliers.max()), threshold=thr, links=len(L))
print(f"pairs compared: {npairs}; most inliers in a pair of different classes: {N.inliers.max()} -> a link needs {thr}"); print('within-class pairs by inliers (translation only):', {k: int((WG.inliers >= k).sum()) for k in (8, 10, 12, 15, 20, 30, 50, 100)}, '| not a pure translation but >= threshold:', int(((W.inliers >= thr)).sum() - len(L)))


def union(files, pairs):
    p = {f: f for f in files}
    def find(x):
        while p[x] != x: p[x] = p[p[x]]; x = p[x]
        return x
    for u, v in pairs: p[find(u)] = find(v)
    return {f: find(f) for f in files}


files = sorted(G); F = union(files, zip(L.a, L.b)); sz = pd.Series(F).value_counts(); J.update(field_components=len(sz), images_in_multi=int(sz[sz > 1].sum()), largest_component=int(sz.max())); print(f'field links only: {len(L)} links; {int(sz[sz > 1].sum())} of {len(files)} images have at least one; {len(sz)} components, largest {sz.max()}, {[int(v) for v in sz.head(12)]}')
H = np.array([[int(c, 16) >> i & 1 for c in h for i in (3, 2, 1, 0)] for h in T.set_index('file').phash16[files]], np.uint8); cf = np.array([cls[f] for f in files]); near = []
for c in CN:                                             # pairs that the perceptual hash calls near-duplicates: a check of the detector with pairs that certainly show the same field
    i = np.where(cf == c)[0]; h = H[i].astype(np.int16); D = (h.sum(1)[:, None] + h.sum(1)[None] - 2 * h @ h.T); near += [(files[i[u]], files[i[v]]) for u, v in zip(*np.where(np.triu(D <= 6, 1)))]
hit = {frozenset(x) for x in zip(L.a, L.b)}; J.update(phash_pairs=len(near), phash_pairs_linked=sum(frozenset(x) in hit for x in near)); print(f"near-duplicate pairs by perceptual hash (6 bits): {len(near)}, of which {J['phash_pairs_linked']} have a field link"); E = union(files, list(zip(L.a, L.b)) + near); es = pd.Series(E).value_counts(); J.update(content_groups=len(es), content_largest=int(es.max())); print(f'content groups (field links and perceptual hash): {len(es)}, largest {es.max()}')
first = {}; C = union(files, list(zip(L.a, L.b)) + [(f, first.setdefault(g, f)) for f, g in G.items()]); cs = pd.Series(C).value_counts(); J.update(joined_groups=len(cs), joined_largest=int(cs.max())); print(f'identity groups ({len(set(G.values()))}) joined by field links: {len(cs)} groups, largest {cs.max()}, {[int(v) for v in cs.head(12)]}')
L['same_identity'] = [G[u] == G[v] for u, v in zip(L.a, L.b)]; P = pd.read_csv(a.names, keep_default_na=False).set_index('file'); s = lambda f: tuple(P.loc[f, ['prefix', 'suffix']]); L['same_series'] = [s(u) == s(v) for u, v in zip(L.a, L.b)]; L['gap'] = [abs(int(P.num[u]) - int(P.num[v])) for u, v in zip(L.a, L.b)]
q = L[L.same_series]; J.update(links_same_series=len(q), links_consecutive=int((q.gap == 1).sum()), links_gap_to5=int(q.gap.between(1, 5).sum()), links_same_identity=int(L.same_identity.sum())); print(f"links inside one name series: {len(q)} of {len(L)}; consecutive numbers {int((q.gap == 1).sum())}, up to 5 apart {int(q.gap.between(1, 5).sum())}; links inside one identity group of the paper: {int(L.same_identity.sum())}")
gs = pd.Series(G).groupby(pd.Series(G)).size(); pairs_id = int((gs * (gs - 1) // 2).sum()); J.update(identity_pairs=pairs_id); print(f'pairs of images that the identity groups join: {pairs_id}; of these with a field link: {int(L.same_identity.sum())} ({100 * L.same_identity.sum() / pairs_id:.1f}%)')
adj = P[P.index.isin(G)].reset_index().sort_values(['cls', 'prefix', 'suffix', 'num']); adj['prev'] = adj.groupby(['cls', 'prefix', 'suffix']).file.shift(); adj['step'] = adj.num - adj.groupby(['cls', 'prefix', 'suffix']).num.shift(); lk = {frozenset(x) for x in zip(L.a, L.b)}; c1 = adj[adj.step == 1]; h = [frozenset((u, v)) in lk for u, v in zip(c1.file, c1.prev)]; J.update(consecutive_pairs=len(c1), consecutive_linked=int(sum(h))); print(f'consecutive captures: {len(c1)} pairs, {sum(h)} ({100 * np.mean(h):.1f}%) share a field'); L.to_csv(f'{a.out}/field_links.csv', index=False)
json.dump({f: E[f] for f in files}, open(f'{a.out}/field_groups.json', 'w'), indent=0)

# contiguous blocks of the capture sequence, cut where the fewest field links cross
bl = {}
for (c, p, u), v in adj.groupby(['cls', 'prefix', 'suffix']):
    f = v.file.tolist(); m = len(f); k = 5 if m >= 25 else 1; at = {x: i for i, x in enumerate(f)}; cross = np.zeros(m + 1, int)
    for x, y in zip(L.a, L.b):
        if x in at and y in at: i, j = sorted((at[x], at[y])); cross[i + 1:j + 1] += 1
    cuts = [0] + [min(range(max(1, round(m * t / k) - m // (4 * k)), min(m, round(m * t / k) + m // (4 * k)) + 1), key=lambda z: (cross[z], abs(z - m * t / k))) for t in range(1, k)] + [m]
    for t in range(k):
        for x in f[cuts[t]:cuts[t + 1]]: bl[x] = f'{c}|{p}|{u}|{t}'
bs = pd.Series(bl).value_counts(); cr = sum(bl[x] != bl[y] for x, y in zip(L.a, L.b)); J.update(blocks=len(bs), largest_block=int(bs.max()), links_between_blocks=int(cr)); print(f'capture blocks: {len(bs)}, sizes {[int(v) for v in bs.head(12)]}; field links between different blocks: {cr}'); json.dump({f: bl[f] for f in files}, open(f'{a.out}/blocks.json', 'w'), indent=0)

# overlap of the two splits; the 40 exact copies removed later belong to the original split
twin = {}; kept = {m: f for f, m in zip(T.file, T.md5) if f in G}
for f, m in zip(T.file, T.md5): twin[f] = f if f in G else kept[m]
nb = {}
for u, v in zip(L.a, L.b): nb.setdefault(u, set()).add(v); nb.setdefault(v, set()).add(u)
rd2 = lambda p: {l.strip().replace('test/', '', 1) for l in open(p) if l.strip()}; new, old = rd2(a.test), rd2(a.original); assert len(new) == 325 and len(old) == 322; rows = []
for name, te, tr in (('original', old, set(T.file) - old), ('corrected', new, set(G) - new)):
    trk = {twin[f] for f in tr}
    for c in CN:
        t = [f for f in te if cls[f] == c]; copy = [f for f in t if twin[f] in trk]; link = [f for f in t if nb.get(twin[f], set()) & trk]; rows.append(dict(split=name, cls=c, test=len(t), exact_copy=len(copy), field_link=len(link), either=len(set(copy) | set(link)), component=len([f for f in t if twin[f] in trk or any(F[twin[f]] == F[x] for x in ())])))
O = pd.DataFrame(rows).drop(columns='component'); tot = O.groupby('split', sort=False)[['test', 'exact_copy', 'field_link', 'either']].sum().reset_index(); tot['cls'] = 'Total'; O = pd.concat([O, tot], ignore_index=True); O['share'] = (100 * O.either / O.test).round(1); O.to_csv(f'{a.out}/overlap_by_split.csv', index=False); print('\nTEST IMAGES THAT SHARE A FIELD WITH A TRAINING IMAGE'); print(O.to_string(index=False))
comp = {F[f] for f in set(G) - new}; J['corrected_test_same_component'] = sum(F[f] in comp for f in new)

# exposure of each locked run to its own images
rel = lambda f: '/'.join(f.split('/')[-2:]); rows = []; per = []
allx = {f for f in new if nb.get(f, set()) - new}
for m in sorted(os.listdir(a.runs)):
    for sd in (42, 43, 44):
        d = f'{a.runs}/{m}/seed{sd}'; K = json.load(open(f'{d}/lock.json')); tr, va = {rel(f) for f in K['train_files']}, {rel(f) for f in K['val_files']}; Q = pd.read_csv(f'{d}/test_predictions.csv'); f = Q.file.map(rel); ok = Q.pred == Q.true; ex = f.map(lambda x: bool(nb.get(x, set()) & (tr | va))); pool = f.isin(allx)
        w = np.array([(Q.true == c).mean() for c in range(4)]); st = lambda z: 100 * sum(w[c] * ok[z & (Q.true == c)].mean() for c in range(4))
        rows.append(dict(model=m, seed=sd, n_train=len(tr), n_val=len(va), exposed=int(ex.sum()), acc_all=100 * ok.mean(), acc_exposed=100 * ok[ex].mean() if ex.any() else np.nan, acc_unexposed=100 * ok[~ex].mean(), acc_unexposed_class_weighted=st(~ex), acc_no_link_to_any_training_image=100 * ok[~pool].mean(), same_class_weighted=st(~pool), errors_all=int((~ok).sum()), errors_unexposed=int((~ok & ~ex).sum())))
R = pd.DataFrame(rows); R.round(2).to_csv(f'{a.out}/exposure_by_run.csv', index=False); print('\nEXPOSURE OF EACH LOCKED RUN TO ITS OWN TRAINING AND VALIDATION IMAGES'); print(R[R.seed == 42].drop(columns=['seed']).round(1).to_string(index=False)); print('\nmean of three seeds'); print(R.groupby('model')[['exposed', 'acc_all', 'acc_unexposed', 'acc_unexposed_class_weighted', 'acc_no_link_to_any_training_image', 'same_class_weighted']].mean().round(2).to_string()); print('exposed test images per run:', int(R.exposed.min()), 'to', int(R.exposed.max()))
J.update(exposed_min=int(R.exposed.min()), exposed_max=int(R.exposed.max()), max_drop_unexposed=float((R.acc_all - R.acc_unexposed).max().round(2)), test_linked=len(allx)); json.dump(J, open(f'{a.out}/field_summary.json', 'w'), indent=1); print(J)
