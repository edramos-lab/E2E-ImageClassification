"""B11. The same classifier, the same images and the same number of training images: only the rule of the split changes.

  image     images split one by one
  grouped   the identity groups of the paper (file name, MD5, perceptual hash)
  field     content groups: no training image shows part of the field of a scored image
  blocks    contiguous blocks of the capture sequence; images linked to a scored image leave the training side
Features: those of b3 (background colour, nuclear colour, nuclear morphology) and, with --deep, the frozen ImageNet features of the eight architectures. Classifier: standardised multinomial
logistic regression. Data: the 2,877 training images. Five folds, --seeds assignments; in every fold the four rules train on the same number of images (the smallest of the four).

Usage: python b11_split_rules.py --features features.npz --groups groups_train.json --field field_groups.json --blocks blocks.json --links field_links.csv --out <dir> [--deep <dir with <model>.npy>] [--seeds 5]
"""
import argparse, glob, json, os, warnings
import numpy as np, pandas as pd
from joblib import Parallel, delayed
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings('ignore'); ap = argparse.ArgumentParser()
for x in ('features', 'groups', 'field', 'blocks', 'links', 'out'): ap.add_argument('--' + x, required=True)
ap.add_argument('--deep'); ap.add_argument('--seeds', type=int, default=5); ap.add_argument('--jobs', type=int, default=4); a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
Z = np.load(a.features, allow_pickle=True); keys = Z['keys'].astype(str); y = Z['y']; g = json.load(open(a.groups)); assert g['keys'] == keys.tolist(); G = {'grouped': np.array(g['groups'])}; pos = {k: i for i, k in enumerate(keys)}
for k, p in (('field', a.field), ('blocks', a.blocks)): m = json.load(open(p)); G[k] = np.array([m[f] for f in keys])
L = pd.read_csv(a.links); L = L[L.a.isin(pos) & L.b.isin(pos)]; nb = [set() for _ in keys]
for u, v in zip(L.a, L.b): nb[pos[u]].add(pos[v]); nb[pos[v]].add(pos[u])


def folds(rule, s):
    kf = StratifiedKFold(5, shuffle=True, random_state=s).split(y, y) if rule == 'image' else StratifiedGroupKFold(5, shuffle=True, random_state=s).split(y, y, G[rule]); out = []
    for tr, te in kf:
        if rule == 'blocks': bad = set().union(*(nb[i] for i in te)); tr = np.array([i for i in tr if i not in bad])
        out.append((tr, te))
    return out


RULES = ('image', 'grouped', 'field', 'blocks'); PLAN = {}
for s in range(a.seeds):
    F = {r: folds(r, s) for r in RULES}; n = min(len(tr) for r in RULES for tr, _ in F[r]); rng = np.random.default_rng(s)
    for r in RULES: PLAN[r, s] = [(np.sort(rng.choice(tr, n, replace=False)), te) for tr, te in F[r]]
expo = {(r, s): sum(bool(nb[i] & set(tr)) for tr, te in PLAN[r, s] for i in te) for r, s in PLAN}; info = pd.DataFrame([dict(rule=r, seed=s, n_train=len(PLAN[r, s][0][0]), scored_with_linked_training_image=expo[r, s], smallest_fold=min(len(te) for _, te in PLAN[r, s]), largest_fold=max(len(te) for _, te in PLAN[r, s])) for r, s in PLAN]); print(info.groupby('rule', sort=False).mean().round(0).drop(columns='seed').to_string())
S = {'background colour': Z['background'], 'nuclear colour': Z['cell'], 'nuclear morphology': Z['morphology']}
if a.deep:
    for f in sorted(glob.glob(f'{a.deep}/*.npy')): S[os.path.basename(f)[:-4]] = np.load(f)


def fit(name, r, s, k):
    tr, te = PLAN[r, s][k]; X = S[name]; p = make_pipeline(StandardScaler(), LogisticRegression(max_iter=300, C=1.0 if X.shape[1] < 100 else .01)).fit(X[tr], y[tr]).predict(X[te]); return name, r, s, te, p


res = Parallel(a.jobs)(delayed(fit)(n, r, s, k) for n in S for r, s in PLAN for k in range(5)); P = {}
for n, r, s, te, p in res: P.setdefault((n, r, s), np.empty(len(y), int))[te] = p
D = pd.DataFrame([dict(features=n, rule=r, seed=s, accuracy=100 * (p == y).mean(), balanced=100 * np.mean([(p[y == c] == c).mean() for c in range(4)]), **{f'recall_{c}': 100 * (p[y == c] == c).mean() for c in range(4)}) for (n, r, s), p in P.items()])
tag = '_deep' if a.deep else ''; D.round(3).to_csv(f'{a.out}/split_rules{tag}.csv', index=False); info.to_csv(f'{a.out}/split_rules_folds.csv', index=False); np.savez_compressed(f'{a.out}/split_rules_predictions{tag}.npz', keys=keys, y=y, **{f'{n}|{r}|{s}': p.astype(np.int8) for (n, r, s), p in P.items()})
print('\nAccuracy (%), mean over assignments'); print(D.pivot_table(index='features', columns='rule', values='accuracy', sort=False)[list(RULES)].round(1).to_string()); print('\nBalanced accuracy (%)'); print(D.pivot_table(index='features', columns='rule', values='balanced', sort=False)[list(RULES)].round(1).to_string()); print('\nSD over assignments'); print(D.pivot_table(index='features', columns='rule', values='accuracy', aggfunc='std', sort=False)[list(RULES)].round(2).to_string())
