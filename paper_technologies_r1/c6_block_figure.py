"""C6. Figure of the capture block that holds most errors (b24): examples of the images, and, along the order of capture of the Pre-B series, the area of the leukocytes and the number of the eight fine-tuned networks
of E2 that classify each training image correctly, with single images and with capture blocks as the rule of the split. The examples are evenly spaced along the order of the files, not chosen by eye.

Usage: python c6_block_figure.py <control_predictions.csv> <blocks.json> <groups_train.json> <b24 folder> <x224.npy> <image_index.csv> <out.pdf> <out.png>"""
import json, os, re, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt, numpy as np, pandas as pd
from cellmask import cell_mask
C, B, G, D, XN, IX, PDF, PNG = sys.argv[1:9]; block = json.load(open(B)); train = set(json.load(open(G))['keys']); J = json.load(open(f'{D}/look.json')); X = np.load(XN, mmap_mode='r'); pos = {f: i for i, f in enumerate(pd.read_csv(IX).file)}
num = lambda f: int(re.search(r'(\d+)', f.split('/')[-1]).group(1)); W = J['block']; ser = W.rsplit('|', 1)[0]; cut = J['last_before_change']; s = sorted((f for f in block if block[f].rsplit('|', 1)[0] == ser and f in train), key=num); n = np.array([num(f) for f in s])
P = pd.read_csv(C); P = P[(P['view'] == 'full') & (P.ratio == 1.0)]; assert P.model.nunique() == 8; R = P.assign(ok=P.pred == P.true).pivot_table(index='file', columns='arm', values='ok', aggfunc='sum').loc[s]; area = [100 * float(cell_mask(np.asarray(X[pos[f]]), 4).mean()) for f in s]
K = 6; pick = lambda v: [v[int(round(i))] for i in np.linspace(0, len(v) - 1, K)]; early = sorted((f for f in train if f.startswith('[Malignant] early Pre-B/')), key=lambda f: (block[f].rsplit('|', 1)[0], num(f), f)); rows = [(f'Pre-B,\ncaptures\n1 to {cut}', pick([f for f in s if num(f) <= cut])), (f'Pre-B,\ncaptures\n{J["first_after_change"]} to {n.max()}', pick([f for f in s if num(f) > cut])), ('early\nPre-B', pick(early))]
plt.rcParams.update({'font.family': 'Arial', 'font.size': 7, 'axes.linewidth': .5, 'pdf.fonttype': 42}); INK, SOFT, GRID, BLUE, ORANGE = '#191919', '#666666', '#e4e4e4', '#257de0', '#f47230'
f = plt.figure(figsize=(5.46, 4.75)); top = f.add_gridspec(3, K, left=.115, right=.995, top=.995, bottom=.475, wspace=.03, hspace=.03); low = f.add_gridspec(2, 1, left=.115, right=.995, top=.425, bottom=.075, hspace=.2, height_ratios=[1, 1.15])
for r, (t, v) in enumerate(rows):
    for c, k in enumerate(v):
        a = f.add_subplot(top[r, c]); a.imshow(X[pos[k]], interpolation='nearest'); a.set_xticks([]); a.set_yticks([]); [q.set_linewidth(.3) for q in a.spines.values()]
        if c == 0: a.set_ylabel(t, rotation=0, ha='right', va='center', labelpad=4, color=INK)
a = f.add_subplot(low[0]); b = f.add_subplot(low[1], sharex=a); ends = [max(num(x) for x in s if block[x] == k) + .5 for k in sorted({block[x] for x in s})]
for q in (a, b):
    q.spines[['top', 'right']].set_visible(False); q.spines[['left', 'bottom']].set_color('#9c9c9c'); q.tick_params(length=2, width=.5, colors=SOFT, labelcolor=INK); q.set_axisbelow(True); q.grid(axis='y', color=GRID, lw=.5); q.axvspan(.5, ends[0], color='#f3f3f3', lw=0, zorder=0); [q.axvline(e, color='#c4c4c4', lw=.6, zorder=.5) for e in ends[:-1]]
a.scatter(n, area, s=3.2, color=SOFT, lw=0, alpha=.75); a.set_ylabel('Leukocyte area\n(% of the image)'); a.set_ylim(0, 72); a.set_yticks([0, 20, 40, 60]); a.tick_params(labelbottom=False); left = [.5] + ends[:-1]; [a.text((u + v) / 2, 66, f'Block {i}', ha='center', va='bottom', color=SOFT, fontsize=6.5) for i, (u, v) in enumerate(zip(left, ends), 1)]
w = 9; smooth = lambda v: pd.Series(np.asarray(v, float)).rolling(w, center=True, min_periods=1).mean(); b.plot(n, smooth(R['blocks']), color=ORANGE, lw=1.4, label='Capture blocks: the whole block is left out of the training set', solid_joinstyle='round'); b.plot(n, smooth(R['image']), color=BLUE, lw=1.4, label='Single images: neighboring captures are in the training set', solid_joinstyle='round')
b.set_ylim(0, 8.4); b.set_yticks([0, 2, 4, 6, 8]); b.set_xlim(0, n.max() + 2); b.set_xticks([1, 100, 200, 300, 400, 500, 600, 700, 800]); b.set_ylabel('Networks that are\nright (of eight)'); b.set_xlabel('Number of the capture in the Pre-B series'); h, l = b.get_legend_handles_labels(); b.legend(h[::-1], l[::-1], loc='lower right', frameon=True, facecolor='white', edgecolor='none', framealpha=1, borderpad=.15, fontsize=7, handlelength=1.6, borderaxespad=.2, labelcolor=INK)
f.align_ylabels([a, b]); f.savefig(PDF, dpi=300); f.savefig(PNG, dpi=200); print('images of the series:', len(s), '| blocks end at', ends, '| shown:', [num(k) for _, v in rows for k in v])
