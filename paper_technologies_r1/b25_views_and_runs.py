"""B25. What one run can show (E2 against E4), the views of E4, the margin that `cells` leaves visible, and E5 next to the locked models. NOT PLANNED: PROTOCOL.md, amendment 15, was fixed after E4 and E5
had been read. Descriptive, without p values.
  two_runs.csv         the capture-block arm trained twice on whole images (`full` in E2, `plain` in E4; only the resize of the training images differs) and its loss with respect to single images
  views.csv            accuracy of the three views, on all the images, on the block of amendment 13 and on the others; views_errors.csv: the errors of the eight networks together
  margin.csv           what `cells` leaves visible: share of the margin, and CIELAB distance to the background of the outer 2 px of the margin and of the nuclei (2,877 images, median by class)
  margin_color.csv     the linear classifier of b11 on the 15 color percentiles of those outer 2 px alone, with the background as reference: same folds and same number of training images as in b11
  full_vs_locked.csv   accuracy on the test images of the models trained on the whole training set (E5) and of the locked models, three seeds each
  e5_errors.csv        the test images that E5 misclassifies; summary.json: the numbers quoted in the text
Usage: python b25_views_and_runs.py <folder with e5/ and view_cells.json> <results folder> <groups_train.json> <x224.npy> <output folder>"""
import glob, json, os, sys, warnings
import cv2, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); warnings.filterwarnings('ignore')
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from cellmask import cell_mask, nucleus
S, R, GT, XN, O = sys.argv[1:6]; os.makedirs(O, exist_ok=True); cv2.setNumThreads(1); pd.set_option('display.width', 220); pd.set_option('display.max_columns', 40); N = {}
NAME = dict(efficientvit_b0='EfficientViT-B0', efficientnet_b0='EfficientNet-B0', convnextv2_tiny='ConvNeXt V2-Tiny', xception41='Xception41', swin_tiny_patch4_window7_224='Swin-Tiny', nextvit_base='NextViT-Base', inception_v4='Inception-v4', deit3_base_patch16_224='DeiT-III-Base/16')
rng = lambda s, d=1: [round(float(s.min()), d), round(float(s.max()), d)]

# ---- E2 and E4 by network, from the table of b24 (its totals are those of b21)
T = pd.read_csv(f'{R}/b24/one_block.csv'); T = T[T.source.isin(['E2', 'E4']) & (T.ratio == 1.0)]; T['model'] = T.model.map(NAME); get = lambda view, arm: T[(T['view'] == view) & (T.arm == arm)].set_index('model').loc[list(NAME.values())]
one, full, plain, nobar, cells = get('full', 'image'), get('full', 'blocks'), get('plain', 'blocks'), get('nobar', 'blocks'), get('cells', 'blocks'); parts = ('all', 'block', 'others')
A = pd.DataFrame({f'{n}_{p}': d[p] for n, d in (('image', one), ('full', full), ('plain', plain)) for p in parts}); A = A.assign(**{f'plain_minus_full_{p}': plain[p] - full[p] for p in parts}, **{f'loss_{n}_{p}': one[p] - d[p] for n, d in (('full', full), ('plain', plain)) for p in parts})
A.round(6).to_csv(f'{O}/two_runs.csv'); print('THE CAPTURE-BLOCK ARM, TRAINED TWICE ON WHOLE IMAGES'); print(A[[c for c in A if 'minus' in c or 'loss' in c]].round(2).to_string())
N['yardstick'] = {p: rng(A[f'plain_minus_full_{p}']) for p in parts}; N['yardstick_mean'] = round(float(A.plain_minus_full_all.mean()), 2); N['loss_full'], N['loss_plain'] = ({p: rng(A[f'loss_{n}_{p}'], 2) for p in parts} for n in ('full', 'plain'))
N['smallest_loss'] = {n: A[f'loss_{n}_all'].idxmin() for n in ('full', 'plain')}; N['share_block'] = {n: round(100 * float(d.errors_block.sum() / d.errors.sum()), 1) for n, d in (('full', full), ('plain', plain), ('nobar', nobar), ('cells', cells))}
V = pd.DataFrame({f'{n}_{p}': d[p] for n, d in (('plain', plain), ('nobar', nobar), ('cells', cells)) for p in parts}); V = V.assign(**{f'bar_{p}': plain[p] - nobar[p] for p in parts}, **{f'rest_{p}': nobar[p] - cells[p] for p in parts}); V.round(6).to_csv(f'{O}/views.csv')
print('\nVIEWS (bar = plain - nobar, rest = nobar - cells)'); print(V.round(1).to_string()); N['views'] = {n: {p: rng(V[f'{n}_{p}']) for p in parts} for n in ('plain', 'nobar', 'cells', 'bar', 'rest')}
E = pd.DataFrame({n: d[['errors', 'errors_block', 'errors_others']].sum() for n, d in (('full', full), ('plain', plain), ('nobar', nobar), ('cells', cells))}).T.astype(int); E.to_csv(f'{O}/views_errors.csv'); print('\nerrors of the eight networks together (8 x 2,877 answers)'); print(E.to_string())
N['errors'] = E.to_dict('index'); N['cells_lower_outside'] = int((V.rest_others > 0).sum()); N['cells_better_inside'] = int((V.rest_block < 0).sum()); N['bar_positive'] = int((V.bar_all > 0).sum()); N['rest_positive'] = int((V.rest_all > 0).sum())

# ---- the margin of `cells`
meta = json.load(open(f'{S}/view_cells.json')); assert meta['rc'] == 'rows 191-223, columns 189-223' and meta['mask_dilation'] == 4; RC = np.zeros((224, 224), bool); RC[191:, 189:] = True; Q = (5, 25, 50, 75, 95)
g = json.load(open(GT)); keys = g['keys']; pos = {f: i for i, f in enumerate(pd.read_csv(f'{R}/b0/image_index.csv').file)}; X = np.load(XN, mmap_mode='r'); rows, F = [], np.empty((len(keys), 15))
for i, k in enumerate(keys):
    x = np.array(X[pos[k]]); nu, c4, c2, far = nucleus(x).astype(bool) & ~RC, cell_mask(x, 4).astype(bool) & ~RC, cell_mask(x, 2).astype(bool) & ~RC, ~cell_mask(x, 10).astype(bool) & ~RC; ring = c4 & ~c2; assert ring.sum() > 50 and far.sum() > 50 and nu.sum() > 0, k
    lab = cv2.cvtColor((x / 255).astype(np.float32), cv2.COLOR_RGB2LAB); m = [lab[z].mean(0) for z in (nu, ring, far)]; F[i] = np.percentile(x[ring], Q, axis=0).ravel()
    rows.append(dict(cls=k.split('/')[0], visible=100 * c4.mean(), margin=100 * (c4 & ~nu).sum() / c4.sum(), outer=100 * ring.sum() / c4.sum(), distance_outer=np.linalg.norm(m[1] - m[2]), distance_nuclei=np.linalg.norm(m[0] - m[2])))
M = pd.DataFrame(rows); t = M.groupby('cls').median(numeric_only=True); t.loc['all'] = M.median(numeric_only=True); t.round(2).to_csv(f'{O}/margin.csv'); print('\nWHAT `cells` LEAVES VISIBLE, median by class (% of the image, % of the visible area, CIELAB distance to the background)'); print(t.round(1).to_string()); N['margin'] = t.round(1).to_dict('index')

# ---- the color of the outer 2 px alone, with the folds and the training sizes of b11 (code of b11)
Z = np.load(f'{R}/b3/features.npz', allow_pickle=True); y = Z['y']; assert Z['keys'].astype(str).tolist() == keys; G = {'grouped': np.array(g['groups'])}
for k, f in (('field', 'field_groups'), ('blocks', 'blocks')): d = json.load(open(f'{R}/b9/{f}.json')); G[k] = np.array([d[q] for q in keys])
idx = {k: i for i, k in enumerate(keys)}; L = pd.read_csv(f'{R}/b9/field_links.csv'); L = L[L.a.isin(idx) & L.b.isin(idx)]; nb = [set() for _ in keys]
for u, v in zip(L.a, L.b): nb[idx[u]].add(idx[v]); nb[idx[v]].add(idx[u])


def folds(rule, s):
    kf = StratifiedKFold(5, shuffle=True, random_state=s).split(y, y) if rule == 'image' else StratifiedGroupKFold(5, shuffle=True, random_state=s).split(y, y, G[rule]); out = []
    for tr, te in kf:
        if rule == 'blocks': bad = set().union(*(nb[i] for i in te)); tr = np.array([i for i in tr if i not in bad])
        out.append((tr, te))
    return out


RULES = ('image', 'grouped', 'field', 'blocks'); res = []
for s in range(5):
    P = {r: folds(r, s) for r in RULES}; n = min(len(tr) for r in RULES for tr, _ in P[r]); gen = np.random.default_rng(s); plan = {r: [(np.sort(gen.choice(tr, n, replace=False)), te) for tr, te in P[r]] for r in RULES}
    for name, D in (('background colour', Z['background']), ('outer 2 px of the margin', F)):
        for r in ('image', 'blocks'):
            p = np.empty(len(y), int)
            for tr, te in plan[r]: p[te] = make_pipeline(StandardScaler(), LogisticRegression(max_iter=300, C=1.0)).fit(D[tr], y[tr]).predict(D[te])
            res.append(dict(features=name, rule=r, seed=s, accuracy=100 * (p == y).mean(), balanced=100 * np.mean([(p[y == c] == c).mean() for c in range(4)])))
C = pd.DataFrame(res); old = pd.read_csv(f'{R}/b11/split_rules.csv'); chk = C[C.features == 'background colour'].merge(old, on=['features', 'rule', 'seed']); assert len(chk) == 10 and (chk.accuracy_x - chk.accuracy_y).abs().max() < .1, 'the folds of b11 are not reproduced'
C = C.groupby(['features', 'rule'])[['accuracy', 'balanced']].agg(['mean', 'std']); C.columns = ['_'.join(c) for c in C.columns]; C.round(3).to_csv(f'{O}/margin_color.csv'); print('\nCOLOR ALONE, linear classifier (%)'); print(C.round(1).to_string()); N['margin_color'] = {f'{a}|{b}': round(v, 1) for (a, b), v in C.accuracy_mean.items()}

# ---- E5 next to the locked models
f5 = pd.read_csv(f'{R}/b22/full_data_by_run.csv'); f5['model'] = f5.model.map(NAME); lk = pd.read_csv(f'{R}/a1/group_accuracy_identity.csv').rename(columns={'acc': 'locked'}); J = f5.merge(lk[['model', 'seed', 'locked']], on=['model', 'seed']); assert len(J) == 24
J = J.groupby('model')[['locked', 'accuracy', 'accuracy_without_link']].agg(['mean', 'std']); J.columns = ['_'.join(c) for c in J.columns]; J['gain'] = J.accuracy_mean - J.locked_mean; J = J.loc[list(NAME.values())]; J.round(6).to_csv(f'{O}/full_vs_locked.csv'); print('\nTEST IMAGES: WHOLE TRAINING SET (E5) AND LOCKED MODELS, three seeds'); print(J.round(2).to_string())
N['e5'] = dict(means=rng(J.accuracy_mean, 2), runs=rng(f5.accuracy, 2), errors=[int(f5.errors.min()), int(f5.errors.max())], total_errors=int(f5.errors.sum()), without_link_means=rng(J.accuracy_without_link_mean, 2), sd=rng(J.accuracy_std, 2), locked_means=rng(J.locked_mean, 2), gain=rng(J.gain, 2), smallest_gain=J.gain.idxmin(), largest_gain=J.gain.idxmax())
D = pd.concat([pd.read_csv(p).assign(model=p.split('/')[-3], seed=p.split('/')[-2]) for p in sorted(glob.glob(f'{S}/e5/*/seed*/test_predictions.csv'))]); block = json.load(open(f'{R}/b9/blocks.json')); W = '[Malignant] Pre-B|Snap||0'; D['hard'] = D.file.map(block) == W; D['wrong'] = D.pred != D.true
e = D[D.wrong].groupby('file').agg(runs=('model', 'size'), networks=('model', 'nunique'), true=('true', 'first'), answers=('pred', lambda s: ' '.join(map(str, sorted(set(s))))), hard=('hard', 'first')).sort_values('runs', ascending=False); e.to_csv(f'{O}/e5_errors.csv'); print(); print(e.to_string()); h = D[D.hard]
N['e5'].update(test_images_in_block=int(h.file.nunique()), answers_in_block=len(h), errors_in_block=int(h.wrong.sum()), images_with_errors=len(e), most_missed=e.index[0], most_missed_runs=int(e.runs.iloc[0]), most_missed_networks=int(e.networks.iloc[0]))
json.dump(N, open(f'{O}/summary.json', 'w'), indent=1); print(); print(json.dumps(N))
