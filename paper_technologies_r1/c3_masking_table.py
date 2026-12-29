"""C3. One table from the masking tests (b4, b5, b15, and b19): share of the 325 test images classified correctly by the locked models of seed 42.
The columns without leukocytes come from b15 and those of the exchange of backgrounds from b19, where the scale bar is removed too; the columns that end in _with_bar are the versions of b5, which keep it.
Usage: python c3_masking_table.py <results folder> <output folder>"""
import glob, json, os, sys
import pandas as pd
R, O = sys.argv[1:3]
N = {'efficientvit_b0': 'EfficientViT-B0', 'efficientnet_b0': 'EfficientNet-B0', 'convnextv2_tiny': 'ConvNeXt V2-Tiny', 'xception41': 'Xception41', 'swin_tiny_patch4_window7_224': 'Swin-Tiny', 'nextvit_base': 'NextViT-Base', 'inception_v4': 'Inception-v4', 'deit3_base_patch16_224': 'DeiT-III-Base/16'}
F = {f.split('fill_')[-1][:-5]: json.load(open(f)) for f in glob.glob(f'{R}/b5/fill_*.json')}
B = pd.concat([pd.read_csv(f) for f in glob.glob(f'{R}/b4/predictions_*.csv')]); B['ok'] = 100. * (B.pred == B.true); P = B.pivot_table(index='model', columns='condition', values='ok')
S = {f.split('bar_')[-1][:-5]: json.load(open(f)) for f in glob.glob(f'{R}/b15/bar_*.json')}; G = {m: json.load(open(f'{R}/b4/{m}.json')) for m in N if os.path.exists(f'{R}/b4/{m}.json')}; E = {f.split('exchange_')[-1][:-5]: json.load(open(f)) for f in glob.glob(f'{R}/b19/exchange_*.json')}; rows = []
for m, n in N.items():
    f, g, z, e = F.get(m, {}), G.get(m, {}), S.get(m, {}), E.get(m, {}); w, c = z.get('accuracy', {}), z.get('changed', {}); q = P.loc[m] if m in P.index else {}
    rows.append(dict(model=n, original=f.get('full'), no_leukocytes=w.get('nc_nobar'), no_leukocytes_with_bar=f.get('bgfill10'), nl_gray=w.get('nc_gray'), nl_other_color=w.get('nc_tint'), nl_follows_color=z.get('tint_follows_donor'), nl_blurred=w.get('nc_blur'), nl_shuffled=w.get('nc_shuffle'), no_bar=w.get('nobar'), changed_no_bar=c.get('nobar'), changed_control=c.get('ctrl'), bar_black100=w.get('bar_black100'), bar_red100=w.get('bar_red100'), bar_black200=w.get('bar_black200'), leukocytes_only=q.get('cells_grey'), same_class_bg=e.get('same'), other_class_bg=e.get('other'), follows_bg=e.get('other_follows_donor'), same_class_bg_with_bar=f.get('swapf_same'), other_class_bg_with_bar=f.get('swapf_other'), follows_bg_with_bar=f.get('swapf_other_follows_donor'),
                     stain_other=q.get('stain_other'), grayscale=q.get('grayscale'), cam_in_cells=100 * g['cam_energy_in_cells'] if g else None, cell_area=100 * g['cell_area'] if g else None, empty_maps=g.get('empty_maps')))
T = pd.DataFrame(rows).round(1); T.to_csv(f'{R}/masking_summary.csv', index=False); print(T.to_string(index=False)); print('missing values:', int(T.isna().sum().sum()))
fm = lambda v: '--' if pd.isna(v) else f'{v:.1f}'
os.makedirs(O, exist_ok=True); open(f'{O}/masking.tex', 'w').write('\n'.join(' & '.join([r['model']] + [fm(r[c]) for c in ('original', 'leukocytes_only', 'same_class_bg', 'other_class_bg', 'follows_bg', 'no_leukocytes', 'nl_gray', 'nl_other_color', 'nl_blurred')]) + r'\\' for r in T.to_dict('records')) + '\n')
