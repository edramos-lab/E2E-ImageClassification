"""A6. DERMS-R next to NetScore, the Pareto front, and TOPSIS (Table 7).

(1) One row per architecture. NetScore = 20 log10(A^2 / (P^0.5 M^0.5)), with the validation accuracy A at r = 1 in percent, the parameters P in millions, and the MACs M in billions (a5).
    The ranks of the other rules are those of a3.
(2) The same 32 options for every method: the eight architectures at the four training fractions r. DERMS-R, TOPSIS, and the Pareto front use the accuracy, the parameters, r, and the standard
    deviation across folds. NetScore uses the accuracy, the parameters, and the MACs: it has no term for the data, so its fraction is only the one with the highest accuracy.
    TOPSIS: vector normalization and equal weights, as in a3. The first choice of TOPSIS and of the weighted product is also computed over 20,000 random weightings.
The accuracy given up is the validation accuracy at r = 1 minus the one at the chosen fraction. It falls by itself when a method chooses more images, so it is not a measure of quality.
Only validation accuracy and cost are used. This analysis was not planned: it was added on 30 December 2026, after the results of the revision were known.

Usage: python a6_four_methods.py --derms derms_r_by_architecture_ratio.csv --methods selection_methods.csv --macs macs_224.csv --out <dir>
"""
import argparse, os
import numpy as np, pandas as pd

ap = argparse.ArgumentParser()
for x in ('derms', 'methods', 'macs', 'out'): ap.add_argument('--' + x, required=True)
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True); S0 = 1e-3
G = pd.read_csv(a.macs).set_index('model'); NAME = G.name.to_dict(); ORDER = list(NAME.values())
D = pd.read_csv(a.derms); D['name'] = D.model.map(NAME); D['gmacs'] = D.model.map(G.gmacs_224); assert len(D) == 32 and D.name.notna().all()
D['dermsr'] = D['mean'] ** 2 / np.sqrt(D.params_M * D.ratio * (1 + D['std'] / S0)); assert np.allclose(D.dermsr, D.derms_r, rtol=1e-6), 'DERMS-R does not reproduce'
D['netscore'] = 20 * np.log10((100 * D['mean']) ** 2 / np.sqrt(D.params_M * D.gmacs))


def topsis(V, sign, w):
    N = V / np.sqrt((V ** 2).sum(0)) * w; best = np.where(sign > 0, N.max(0), N.min(0)); worst = np.where(sign > 0, N.min(0), N.max(0))
    dp, dm = np.sqrt(((N - best) ** 2).sum(1)), np.sqrt(((N - worst) ** 2).sum(1)); return dm / (dp + dm)


def on_front(X): return np.array([not any((X[j] >= X[i]).all() and (X[j] > X[i]).any() for j in range(len(X))) for i in range(len(X))])


# ---------- (1) one row per architecture
C = pd.read_csv(a.methods).set_index('name').loc[ORDER]; full = D[D.ratio == 1].set_index('name').loc[ORDER]; assert np.allclose(C.val_full, 100 * full['mean'], atol=1e-3)
C['gmacs'] = full.gmacs; C['netscore'] = full.netscore; C['netscore_rank'] = C.netscore.rank(ascending=False).astype(int)
C['netscore_if_macs_plus_1pct'] = 20 * np.log10((100 * full['mean']) ** 2 / np.sqrt(full.params_M * 1.01 * full.gmacs))
A = C[['val_full', 'params_M', 'gmacs', 'latency_ms', 'energy_mJ', 'dermsr_rank', 'netscore', 'netscore_rank', 'topsis_rank', 'wsum_rank', 'pareto_val', 'netscore_if_macs_plus_1pct']]
A.round(4).to_csv(f'{a.out}/architectures.csv'); print(A.round(3).to_string()); q = C.netscore.sort_values(ascending=False)
print('NetScore, ranks 3 to 5:', q.index[2:5].tolist(), f'within {q.iloc[2] - q.iloc[4]:.3f}; next ones at {q.iloc[1] - q.iloc[2]:.1f} above and {q.iloc[4] - q.iloc[5]:.1f} below; 1% more MACs moves the score by {(C.netscore - C.netscore_if_macs_plus_1pct).max():.3f}')

# ---------- (2) the same 32 options for every method
sign = np.array([1, -1, -1, -1]); V = D[['mean', 'params_M', 'ratio', 'std']].to_numpy(float); D['topsis'] = topsis(V, sign, np.full(4, .25)); D['on_front'] = on_front(V * sign)
D[['name', 'ratio', 'mean', 'std', 'params_M', 'gmacs', 'dermsr', 'netscore', 'topsis', 'on_front']].round(6).to_csv(f'{a.out}/options.csv', index=False); rows = []
for key, lab in (('dermsr', 'DERMS-R'), ('netscore', 'NetScore'), ('topsis', 'TOPSIS')):
    top = D.loc[D[key].idxmax()]; b = D.loc[D.groupby('name')[key].idxmax()].set_index('name').loc[ORDER]; loss = 100 * (full['mean'] - b['mean'])
    rows.append(dict(method=lab, first_model=top['name'], first_r=top.ratio, fractions='; '.join(f'{r:.2f} ({n})' for r, n in b.ratio.value_counts().sort_index().items()), loss_min=loss.min(), loss_mean=loss.mean(), loss_max=loss.max(),
                     order=' > '.join(b[key].sort_values(ascending=False).index)))
rows.append(dict(method='Pareto front', first_model='', fractions=f'{int(D.on_front.sum())} of {len(D)} options, {D[D.on_front].name.nunique()} of 8 architectures', order='never on it: ' + ', '.join(n for n in ORDER if not D[D.on_front].name.eq(n).any())))
M = pd.DataFrame(rows); M.round(4).to_csv(f'{a.out}/methods.csv', index=False); print('\nThe same 32 options'); print(M.to_string(index=False))
W = np.random.default_rng(0).dirichlet(np.ones(4), 20000); T = np.column_stack([np.log(D['mean']), -np.log(D.params_M), -np.log(D.ratio), -np.log(1 + D['std'] / S0)]); rows = []      # the weighted product of DERMS-R with the same weights as exponents
for lab, pick in (('TOPSIS', [int(np.argmax(topsis(V, sign, w))) for w in W]), ('weighted product (form of DERMS-R)', (W @ T.T).argmax(1))):
    f = pd.Series(pick).value_counts(); rows += [dict(method=lab, name=D.name.iloc[i], ratio=D.ratio.iloc[i], share=100 * n / len(W)) for i, n in f.items()]
R = pd.DataFrame(rows); R.round(3).to_csv(f'{a.out}/random_weights.csv', index=False)
print('\nFirst choice over 20,000 random weightings (%), by architecture'); print(R.pivot_table(index='name', columns='method', values='share', aggfunc='sum').reindex(ORDER).fillna(0).round(1).to_string())
print('by training fraction'); print(R.pivot_table(index='ratio', columns='method', values='share', aggfunc='sum').fillna(0).round(1).to_string())
print('EfficientViT-B0 at r = 0.25:', R[(R['name'] == 'EfficientViT-B0') & (R.ratio == .25)].set_index('method').share.round(1).to_dict())
