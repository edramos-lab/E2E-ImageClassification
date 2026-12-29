"""B27. Checks made after the revised text had been read against the results (26 December 2026). None was planned; each one tests how far a statement of the text holds.
  pareto_fronts.csv          models on the Pareto front (accuracy, parameters, latency, energy) when the accuracy is another one: whole training set (the one of the text), r*, nested cross-validation, three-seed test accuracy
  same_settings_block.csv    first Pre-B block: accuracy of the networks whose nested run has the learning rate, batch size and seed of the two runs with capture blocks (b24, sources E1, E2 and E4)
  simultaneous_pairs.csv     pairs of architectures whose simultaneous 95% interval excludes zero, by seed
  calibration_overlap.csv    INT8 calibration images that share part of their field with a test image (none of them is a test image)
Usage: python b27_robustness_checks.py <results dir> <out dir>"""
import json, os, sys
import pandas as pd
R, O = sys.argv[1:3]; os.makedirs(O, exist_ok=True); COST = ('params_M', 'latency_ms', 'energy_mJ')
NAME = dict(efficientvit_b0='EfficientViT-B0', efficientnet_b0='EfficientNet-B0', convnextv2_tiny='ConvNeXt V2-Tiny', xception41='Xception41', swin_tiny_patch4_window7_224='Swin-Tiny', nextvit_base='NextViT-Base', inception_v4='Inception-v4', deit3_base_patch16_224='DeiT-III-Base/16')

# 1. Pareto front with other accuracies
s = pd.read_csv(f'{R}/a3/selection_methods.csv').set_index('name'); s['nested'] = pd.read_csv(f'{R}/b22/nested_accuracy.csv').set_index('model').accuracy.rename(NAME); assert s.nested.notna().all()


def front(acc):
    beats = lambda b, a: acc[b] >= acc[a] and all(s[c][b] <= s[c][a] for c in COST) and (acc[b] > acc[a] or any(s[c][b] < s[c][a] for c in COST))
    return [a for a in s.index if not any(beats(b, a) for b in s.index if b != a)]


rows = [dict(accuracy=label, models=len(front(s[c])), front='; '.join(front(s[c])), **{k: round(s[c][k], 2) for k in s.index}) for label, c in (('validation, whole training set', 'val_full'), ('validation, fraction r*', 'val_rstar'), ('nested cross-validation', 'nested'), ('test, mean of three seeds', 'test_mean3'))]
F = pd.DataFrame(rows); F.to_csv(f'{O}/pareto_fronts.csv', index=False); print(F[['accuracy', 'front']].to_string(index=False)); assert F.front[0] == '; '.join(s.index[s.pareto_val])

# 2. the same settings, seed and block: how much does one network change from run to run?
n, r = pd.read_csv(f'{R}/ws/nested_outer.csv'), pd.read_csv(f'{R}/ws/split_rule_runs.csv'); f = int(json.load(open(f'{R}/b26/summary.json'))['fold_of_the_block'][0]); r = r[(r.arm == 'blocks') & (r.ratio == 1.0) & (r.fold == f)].copy(); r['seed'] += r.fold   # the seed of a fit is seed + fold
b = pd.read_csv(f'{R}/b24/one_block.csv'); b = b[(b.arm == 'blocks') & (b.ratio == 1.0)].set_index(['source', 'view', 'model']); rows = []
for m in NAME:
    q = [n[(n.model == m) & (n.fold == f)].iloc[0]] + [r[(r.model == m) & (r['view'] == v)].iloc[0] for v in ('full', 'plain')]
    if len({(float(x.lr), int(x.batch), int(x.seed)) for x in q}) > 1: continue   # the nested run chose another configuration
    v = [b.loc[k + (m,), 'block'] for k in (('E1', 'full'), ('E2', 'full'), ('E4', 'plain'))]; rows.append(dict(model=m, fold=f, lr=q[0].lr, batch=int(q[0].batch), seed=int(q[0].seed), n_train_nested=int(q[0].n_train), n_train_split_rule=int(q[1].n_train), nested=round(v[0], 1), split_rule=round(v[1], 1), second_run=round(v[2], 1), spread=round(max(v) - min(v), 1)))
pd.DataFrame(rows).to_csv(f'{O}/same_settings_block.csv', index=False); print(pd.DataFrame(rows).to_string(index=False))

# 3. simultaneous intervals: pairs that differ in more than one seed
g = pd.read_csv(f'{R}/a1/group_pairs_identity.csv'); g = g[g.sig_simultaneous]; k = g.groupby(['a', 'b']).agg(seeds=('seed', lambda v: ' '.join(map(str, v))), n_seeds=('seed', 'size'), differences=('diff', lambda v: ' '.join(f'{x:+.2f}' for x in v)), same_direction=('diff', lambda v: bool((v > 0).all() or (v < 0).all()))).reset_index()
k.to_csv(f'{O}/simultaneous_pairs.csv', index=False); print(g.groupby('seed').size().to_dict()); print(k[k.n_seeds > 1].to_string(index=False))

# 4. calibration images of the INT8 engines
p = f'{R}/jetson/int8/calibration_images.json'
if os.path.exists(p):
    test = set(pd.read_csv(f'{R}/ws/full_data_predictions.csv').file); assert len(test) == 325, len(test)
    l = pd.read_csv(f'{R}/b9/field_links.csv'); near = {a for a, b in zip(l.a, l.b) if b in test} | {b for a, b in zip(l.a, l.b) if a in test}
    c = pd.DataFrame([dict(model=m, images=len(v), test_images=len(set(v) & test), share_a_field_with_a_test_image=len(set(v) & near)) for m, v in json.load(open(p)).items()]); assert (c.images == 128).all() and (c.test_images == 0).all(); c.to_csv(f'{O}/calibration_overlap.csv', index=False); print(c.to_string(index=False))
