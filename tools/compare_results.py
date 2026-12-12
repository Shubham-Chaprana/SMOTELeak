"""Recalculate condition-level agreement from converted author archive and local raw CSV."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
root=Path(__file__).resolve().parents[1]/'results/reproduction'
out=root/'comparison'
a=pd.read_csv(out/'original_raw.csv'); b=pd.read_csv(root/'full/raw.csv',keep_default_na=False)
b=b[b.error.eq('')].copy()
for d in (a,b):
    for c in ('Correct','Incorrect'): d[c]=pd.to_numeric(d[c],errors='coerce')
    d['Inflation']=d.Incorrect-d.Correct
cols=['Correct','Incorrect','Inflation']; keys=['N','Balance']
m=a.groupby(keys)[cols].mean().join(b.groupby(keys)[cols].mean(),lsuffix='_original',rsuffix='_ours')
m.to_csv(out/'condition_comparison.csv'); stats={}
for c in cols:
    x,y=m[c+'_original'],m[c+'_ours']; delta=y-x
    stats[c]=dict(original_mean=x.mean(),ours_mean=y.mean(),mae=delta.abs().mean(),rmse=np.sqrt((delta**2).mean()),correlation=x.corr(y))
(out/'metrics.json').write_text(json.dumps(stats,indent=2)); print(json.dumps(stats,indent=2))
