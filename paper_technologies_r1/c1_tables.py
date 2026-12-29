"""C1. LaTeX rows of the new manuscript tables, written from the result files so that no number is typed by hand.
Usage: python c1_tables.py <results folder> <output folder>"""
import os, sys
import pandas as pd

R, O = sys.argv[1:3]; os.makedirs(O, exist_ok=True)
ORD = ['EfficientViT-B0', 'EfficientNet-B0', 'ConvNeXt V2-Tiny', 'Xception41', 'Swin-Tiny', 'NextViT-Base', 'Inception-v4', 'DeiT-III-Base/16']


def out(name, rows):
    t = '\n'.join(' & '.join(str(c) for c in r) + '\\\\' for r in rows); open(f'{O}/{name}.tex', 'w').write(t + '\n'); print(f'--- {name}\n{t}')


pm = lambda m, s, d=2: f'{m:.{d}f} $\\pm$ {s:.{d}f}'
# equal data, identical folds (r = 1.0)
e = pd.read_csv(f'{R}/a2/equal_data_cv.csv'); e1 = e[e.ratio == 1.0].set_index('model'); l = pd.read_csv(f'{R}/a2/selection_corrected_cv.csv'); l1 = l[l.ratio == 1.0].set_index('model')
out('equal_data', [[m, pm(e1.best_mean[m], e1.best_sd[m]), pm(e1.last_mean[m], e1.last_sd[m]), f'{e1.last_min[m]:.2f}', f'{l1.corrected_images[m]:.2f}', int(l1.errors[m])] for m in ORD])
# per class, three seeds
g = pd.read_csv(f'{R}/a1/per_class_3seeds.csv').set_index(['model', 'cls']); s = pd.read_csv(f'{R}/a1/per_class_by_seed.csv'); b = s[s.cls == 'Benign']
mf = s.groupby(['model', 'seed']).f1.mean().unstack(); by = lambda c: b.pivot(index='model', columns='seed', values=c).astype(float).astype(int)
bp, mb, er = by('benign_as_early_preB'), by('malignant_as_benign'), by('errors')
out('per_class_3seeds', [[m, *(pm(g.loc[(m, c), 'recall_mean'], g.loc[(m, c), 'recall_std'], 1) for c in ('Benign', 'Pre-B', 'Pro-B', 'early Pre-B')), pm(mf.loc[m].mean(), mf.loc[m].std(ddof=1), 1), '/'.join(map(str, er.loc[m])), '/'.join(map(str, bp.loc[m])), '/'.join(map(str, mb.loc[m]))] for m in ORD])
# DERMS-R against simpler rules
c = pd.read_csv(f'{R}/a3/selection_methods.csv').set_index('name')
out('selection_rules', [[m, f'{c.val_full[m]:.2f}', f'{c.params_M[m]:.1f}', f'{c.latency_ms[m]:.2f}', f'{c.energy_mJ[m]:.1f}', c.dermsr_rank[m], 'yes' if c.pareto_val[m] else 'no', c.topsis_rank[m], c.wsum_rank[m], pm(c.test_mean3[m], c.test_sd3[m])] for m in ORD])
f = pd.read_csv(f'{R}/a3/fraction_rules.csv').set_index('model'); out('fraction_rules', [[m, f'{f.r_dermsr[m]:.2f}', f'{f.loss_dermsr[m]:.2f}', f"{f['r_within_0.5'][m]:.2f}", f"{f['r_within_1.0'][m]:.2f}", f"{f['r_within_2.0'][m]:.2f}"] for m in ORD])
# INT8 against FP16, November session
n = pd.read_csv(f'{R}/a4/november_int8_vs_fp16.csv').set_index('model')
out('int8_november', [[m, n['INT8 layers'][m], f"{n['agree FP32 %'][m]:.2f}", f"{n['FP16 ms'][m]:.2f}", f"{n['INT8 ms'][m]:.2f}", f"{n['FP16 mJ'][m]:.1f}", f"{n['INT8 mJ'][m]:.1f}", f"{n['energy change %'][m]:+.0f}".replace('-', '$-$').replace('+', '$+$')] for m in n.index])
