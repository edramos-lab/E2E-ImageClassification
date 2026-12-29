"""C5. Figure with examples of the modified test images (b4, b5, b15): one test image per class, one column per version.
The images are built by the code of b15 (run without models), so the figure shows what the networks received. The donor of the background and of the colour belongs to another class.

Usage: python c5_masking_figure.py <b15 script> <out.png> <out.pdf> --pick 3 11 5 7 -- <arguments of b15 without --models and --montage>
"""
import runpy, sys
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt, numpy as np

i = sys.argv.index('--'); src, png, pdf = sys.argv[1:4]; pick = [int(v) for v in sys.argv[sys.argv.index('--pick') + 1:i]]; sys.argv = [src] + sys.argv[i + 1:]; g = runpy.run_path(src, run_name='figure')
X, y, S, M, don = (g[k] for k in ('X', 'y', 'sets', 'M4', 'don')); ix = [np.where(y == c)[0][k] for c, k in enumerate(pick)]; N0 = S['nc_nobar']
V = [('Original', X), ('Leukocytes only', np.where(M[..., None], X, 235).astype(np.uint8)), ('Background of\nanother class', np.where(M[..., None], X, N0[don]).astype(np.uint8)), ('No leukocytes,\nno scale bar', N0), ('... in gray', S['nc_gray']), ('... color of\nanother class', S['nc_tint']), ('... blurred', S['nc_blur'])]
plt.rcParams.update({'font.family': 'sans-serif', 'font.size': 7}); f, ax = plt.subplots(4, len(V), figsize=(7.1, 4.3), gridspec_kw=dict(wspace=.03, hspace=.03, left=.075, right=.998, top=.925, bottom=.004))
for r, k in enumerate(ix):
    for c, (t, v) in enumerate(V):
        q = ax[r, c]; q.imshow(v[k], interpolation='nearest'); q.set_xticks([]); q.set_yticks([]); [s.set_linewidth(.3) for s in q.spines.values()]
        if r == 0: q.set_title(t, fontsize=7, pad=3)
    ax[r, 0].set_ylabel(['Benign', 'Pre-B', 'Pro-B', 'early Pre-B'][r], fontsize=7, labelpad=3)
f.savefig(png, dpi=300); f.savefig(pdf, dpi=300); print('test images shown:', [g['files'][k] for k in ix], '| donors:', [g['files'][don[k]] for k in ix])
