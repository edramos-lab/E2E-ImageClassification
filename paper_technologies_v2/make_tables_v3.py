"""LaTeX table bodies (Tables 6, 7 and 8 of the manuscript) from the v3 analysis files; prints them for edits3.py."""
import pandas as pd, numpy as np, ast, json
V='v3'
acc=pd.read_csv(f'{V}/agg/accuracy_by_seed.csv').set_index('key')
p=pd.read_csv('cv_rerun/rstar/rstar_pooled.csv'); star=p[p.is_r_star].set_index('model')
met=pd.read_csv(f'{V}/metrics_seed42.csv'); name2key={r.model:k for k,r in acc.iterrows()}
pc=pd.read_csv(f'{V}/agg/per_class_seed42.csv'); cal=pd.read_csv(f'{V}/agg/calibration_seed42.csv')
order=list(star.sort_values('derms_r',ascending=False).index)
rows=[]
for i,k in enumerate(order,1):
    a=acc.loc[k]; s=star.loc[k]
    rows.append(f"{i} & {a.model} & {s.params_M:.1f} & {s.ratio:.2f} & {100*s['mean']:.2f} & {s.derms_r:.3f} & {a.acc_seed42:.2f} [{a.ci_lo:.2f}, {a.ci_hi:.2f}] & {a['mean']:.2f} $\\pm$ {a.sd:.2f}\\\\")
open(f'{V}/table_results.tex','w').write('\n'.join(rows)+'\n')
rows=[]
for r in pc.itertuples():
    e=cal[cal.model==r.model].iloc[0]
    rows.append(f"{r.model} & {r.errors} & {r.B_to_eP} & {r.benign_recall:.1f} & {r.eP_precision:.1f} & {r.macro_f1:.2f} & {e.ece:.3f}\\\\")
open(f'{V}/table_perclass.tex','w').write('\n'.join(rows)+'\n')
rows=[]
for r in met.itertuples():
    e=cal[cal.model==r.model].iloc[0]
    rows.append(f"{r.model} & {r.acc:.2f} & {r.prec:.2f} & {r.rec:.2f} & {r.f1:.2f} & {r.mcc:.3f} & {e.brier:.3f} & {r.auc_min:.4f}\\\\")
open(f'{V}/table_metrics.tex','w').write('\n'.join(rows)+'\n')
for f in ('results','perclass','metrics'): print(open(f'{V}/table_{f}.tex').read())
