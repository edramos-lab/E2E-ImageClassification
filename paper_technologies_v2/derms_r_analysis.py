"""DERMS-R from the Stage 2 fold results, with the parameter counts of the models as trained (four-class head),
a sensitivity analysis of the exponents and constants, and Figure 7 (validation accuracy against the ratio r).
Usage: python derms_r_analysis.py --folds stage2_fold_results.csv --out <dir>
"""
import argparse, itertools, json, os
from collections import Counter
import numpy as np, pandas as pd
from scipy.stats import spearmanr
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt

# trainable parameters (millions) of timm 1.0.29 models built with num_classes=4
P4 = {'efficientvit_b0': 2.134, 'efficientnet_b0': 4.013, 'xception41': 24.929, 'swin_tiny_patch4_window7_224': 27.522,
      'convnextv2_tiny': 27.870, 'inception_v4': 41.149, 'nextvit_base': 43.798, 'deit3_base_patch16_224': 85.819}
NAME = {'efficientvit_b0': 'EfficientViT-B0', 'efficientnet_b0': 'EfficientNet-B0', 'xception41': 'Xception41',
        'swin_tiny_patch4_window7_224': 'Swin-Tiny', 'convnextv2_tiny': 'ConvNeXt V2-Tiny', 'inception_v4': 'Inception-v4',
        'nextvit_base': 'NextViT-Base', 'deit3_base_patch16_224': 'DeiT-III-Base/16'}

def derms(a, P, r, s, ea=2, ep=.5, er=.5, es=.5, s0=1e-3):
    return a ** ea / (P ** ep * r ** er * (1 + s / s0) ** es)

def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--folds', required=True); ap.add_argument('--out', required=True)
    ap.add_argument('--pooled', action='store_true', help='--folds is rstar_pooled.csv (model, ratio, mean, sd of the three fold assignments)')
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    d = pd.read_csv(a.folds)
    if a.pooled:
        g = d[['model', 'ratio', 'mean', 'sd']].rename(columns={'sd': 'std'}); g['count'] = 15
    else:
        g = d.groupby(['model', 'ratio'])['best_val_acc'].agg(['mean', 'std', 'count']).reset_index()
        assert (g['count'] == 5).all()
    g['params_M'] = g.model.map(P4)
    g['derms_r'] = [derms(r['mean'], r.params_M, r.ratio, r['std']) for _, r in g.iterrows()]
    g['is_r_star'] = g.groupby('model').derms_r.transform('max') == g.derms_r
    g.to_csv(f'{a.out}/derms_r_by_architecture_ratio.csv', index=False)
    star = g[g.is_r_star].sort_values('derms_r', ascending=False)
    star.to_csv(f'{a.out}/derms_r_star.csv', index=False)
    print(star[['model', 'params_M', 'ratio', 'mean', 'std', 'derms_r']].to_string())

    def best(**k):
        out = {}
        for m in P4:
            s = g[g.model == m]
            v = [derms(r['mean'], P4[m], r.ratio, r['std'], **k) for _, r in s.iterrows()]
            i = int(np.argmax(v)); out[m] = (v[i], float(s.iloc[i].ratio))
        return out
    base = best(); order = sorted(base, key=lambda m: -base[m][0])
    sizes = [P4[m] for m in order]
    rows = []
    for ea, ep, er, es, s0 in itertools.product([1, 2, 3], [.25, .5, 1], [.25, .5, 1], [.25, .5, 1], [5e-4, 1e-3, 5e-3, 1e-2]):
        b = best(ea=ea, ep=ep, er=er, es=es, s0=s0); o = sorted(b, key=lambda m: -b[m][0])
        rows.append(dict(ea=ea, ep=ep, er=er, es=es, s0=s0, first=o[0], second=o[1], same_order=o == order,
                         same_rstar=all(b[m][1] == base[m][1] for m in P4),
                         rho_size=spearmanr([b[m][0] for m in order], [-x for x in sizes]).correlation))
    s = pd.DataFrame(rows); s.to_csv(f'{a.out}/derms_r_sensitivity_grid.csv', index=False)
    summ = dict(n=len(s), same_order=int(s.same_order.sum()), top2_same=int(sum({r['first'], r['second']} == {'efficientvit_b0', 'efficientnet_b0'} for _, r in s.iterrows())),
                same_rstar=int(s.same_rstar.sum()), rho_size_median=float(s.rho_size.median()), rho_size_min=float(s.rho_size.min()),
                rho_base=float(spearmanr([base[m][0] for m in order], [-x for x in sizes]).correlation),
                first_counts=Counter(s['first']), acc2_range=float(max(r['mean'] ** 2 for _, r in star.iterrows()) / min(r['mean'] ** 2 for _, r in star.iterrows())),
                size_term_range=float(np.sqrt(max(star.params_M)) / np.sqrt(min(star.params_M))))
    json.dump(summ, open(f'{a.out}/derms_r_sensitivity_summary.json', 'w'), indent=1, default=int)
    print(summ)

    # Figure 7
    ratios = [0.1, 0.25, 0.5, 1.0]
    lo = (g['mean'] - g['std']).min()
    fig, axs = plt.subplots(2, 4, figsize=(12, 5.6), sharex=True, sharey=True)
    for ax, m in zip(axs.flat, sorted(P4, key=lambda m: P4[m])):
        s_ = g[g.model == m].sort_values('ratio')
        ax.errorbar(s_.ratio, 100 * s_['mean'], yerr=100 * s_['std'], fmt='-o', ms=4, capsize=3, color='#1f4e79', lw=1.2)
        k = s_[s_.is_r_star].iloc[0]
        ax.plot([k.ratio], [100 * k['mean']], 'o', ms=9, color='#c0392b', zorder=3)
        ax.set_title(f'{NAME[m]} ({P4[m]:.1f} M)', fontsize=9); ax.grid(alpha=.3)
        ax.set_xticks(ratios); ax.set_xticklabels(['0.10', '0.25', '0.50', '1.00'], fontsize=8)
    ymin = np.floor(100 * lo / 5) * 5
    axs[0, 0].set_ylim(ymin, 101)
    for ax in axs[:, 0]: ax.set_ylabel('Validation accuracy (%)')
    for ax in axs[1]: ax.set_xlabel('Fraction of training set, $r$')
    fig.tight_layout(); fig.savefig(f'{a.out}/figure_cv_ratio.pdf'); print('ymin', ymin)

if __name__ == '__main__':
    main()
