"""C4. Table of the split-rule experiment (b11, b11 --deep): balanced or plain accuracy of the same classifiers under four split rules, mean over the assignments.

Usage: python c4_split_rules_table.py <results/b11> <tables> [--metric accuracy|balanced]
"""
import os, sys
import pandas as pd

src, dst = sys.argv[1:3]; metric = 'balanced' if '--metric' in sys.argv and sys.argv[sys.argv.index('--metric') + 1] == 'balanced' else 'accuracy'
D = pd.concat([pd.read_csv(f'{src}/{f}') for f in ('split_rules.csv', 'split_rules_deep.csv') if os.path.exists(f'{src}/{f}')]).drop_duplicates(['features', 'rule', 'seed'])
N = {'background colour': 'Color of the background', 'nuclear colour': 'Color of the nuclei', 'nuclear morphology': 'Shape and texture of the nuclei', 'efficientvit_b0': 'EfficientViT-B0', 'efficientnet_b0': 'EfficientNet-B0', 'convnextv2_tiny': 'ConvNeXt V2-Tiny',
     'xception41': 'Xception41', 'swin_tiny_patch4_window7_224': 'Swin-Tiny', 'nextvit_base': 'NextViT-Base', 'inception_v4': 'Inception-v4', 'deit3_base_patch16_224': 'DeiT-III-Base/16'}
R = ['image', 'grouped', 'field', 'blocks']; P = D.pivot_table(index='features', columns='rule', values=metric)[R]; P = P.loc[[k for k in N if k in P.index]]; S = D.pivot_table(index='features', columns='rule', values=metric, aggfunc='std')[R].loc[P.index]
rows = []
for i, k in enumerate(P.index):
    if i == 3: rows.append(r'\midrule')
    rows.append(N[k] + ' & ' + ' & '.join(f'{P.loc[k, r]:.1f}' for r in R) + r'\\')
open(f'{dst}/split_rules.tex', 'w').write('\n'.join(rows) + '\n'); print(P.round(2).assign(blocks_minus_image=(P.blocks - P.image).round(2), grouped_minus_image=(P.grouped - P.image).round(2), field_minus_image=(P.field - P.image).round(2)).to_string()); print('largest SD over assignments', S.max().max().round(2))
