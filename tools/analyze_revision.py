"""Validate supplementary experiments and summarize Monte Carlo variability."""
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd
from scipy.stats import t

ROOT = Path(__file__).resolve().parents[1]
KEY = ['N', 'Balance', 'repetition']


def read(path):
    return pd.read_csv(ROOT / path, float_precision='round_trip')


def paired(frame, columns):
    rows = []
    for (n, b), group in frame.groupby(['N', 'Balance']):
        for col in columns:
            x = group[col]
            sd = x.std()
            half = t.ppf(.975, len(x)-1)*sd/np.sqrt(len(x))
            rows.append(dict(N=n, Balance=b, contrast=col, count=len(x), mean=x.mean(), sd=sd,
                             ci_lower=x.mean()-half, ci_upper=x.mean()+half, positive=int((x>0).sum())))
    return pd.DataFrame(rows)


def main():
    out = ROOT / 'results/revision_analysis'
    out.mkdir(exist_ok=True)
    a = read('results/auxiliary/full/raw.csv')
    c = read('results/controlled/full/raw.csv')
    assert len(a) == len(c) == 1500
    assert not a.duplicated(KEY).any()
    pd.testing.assert_frame_equal(a[c.columns].sort_values(KEY).reset_index(drop=True), c.sort_values(KEY).reset_index(drop=True))
    assert set(map(tuple,a[KEY].values)) == {(n,b,r) for n in [250,500,1000] for b in [10,25,50,75,100] for r in range(100)}
    meta = json.loads((ROOT/'results/auxiliary/full/config.json').read_text())
    assert meta['original_scores_exact'] and meta['comparisons']==1500
    assert meta['script_sha256']==hashlib.sha256((ROOT/'src/auxiliary_control.py').read_bytes()).hexdigest()
    for col in ['baseline','correct_smote','contaminated_smote','auxiliary_smote','conventional_smote']:
        assert a[col].between(0,1).all()
    for col,left,right in [('auxiliary_minus_correct','auxiliary_smote','correct_smote'),('contaminated_minus_auxiliary','contaminated_smote','auxiliary_smote'),('conventional_minus_correct','conventional_smote','correct_smote')]:
        np.testing.assert_allclose(a[col],a[left]-a[right],atol=1e-15,rtol=0)
    aa=paired(a,['auxiliary_minus_correct','contaminated_minus_auxiliary','conventional_minus_correct'])
    aa.to_csv(out/'auxiliary_contrasts.csv',index=False)
    p=read('results/parameter_sensitivity/full/raw.csv')
    r=read('results/reproduction/full/raw.csv')
    assert len(p)==2000 and not p.duplicated(KEY).any()
    assert set(map(tuple,p[KEY].values)) == {(n,b,k) for n in [100,250,500,1000] for b in [10,25,50,75,100] for k in range(100)}
    m=p.merge(r,on=KEY+['seed'],suffixes=('_article','_archive'),validate='one_to_one')
    assert len(m)==2000 and m[['error_article','error_archive']].isna().all().all()
    for s in ['article','archive']:
        for col in ['Correct','Incorrect']: assert m[col+'_'+s].between(0,1).all()
        m['inflation_'+s]=m['Incorrect_'+s]-m['Correct_'+s]
    m['inflation_difference']=m.inflation_article-m.inflation_archive
    paired(m,['inflation_article','inflation_archive','inflation_difference']).to_csv(out/'parameter_contrasts.csv',index=False)
    o=read('results/reproduction/comparison/original_raw.csv')
    assert len(o)==len(r)==8000 and not o.duplicated(KEY).any() and not r.duplicated(KEY).any()
    rows=[]
    for (n,b),g in r.groupby(['N','Balance']):
        h=o[(o.N==n)&(o.Balance==b)]
        for metric in ['Correct','Incorrect','inflation']:
            x=(g.Incorrect-g.Correct if metric=='inflation' else g[metric]).dropna()
            y=(h.Incorrect-h.Correct if metric=='inflation' else h[metric]).dropna()
            if not len(x): continue
            se=np.sqrt(x.var()/len(x)+y.var()/len(y))
            delta=x.mean()-y.mean()
            rows.append(dict(N=n,Balance=b,metric=metric,n_reproduced=len(x),n_original=len(y),difference=delta,mcse=se,standardized_difference=delta/se if se else np.nan))
    pd.DataFrame(rows).to_csv(out/'reproduction_mcse.csv',index=False)
    w=read('results/real_world/full/raw.csv')
    assert len(w)==18000 and not w.duplicated(['dataset','model','pipeline','repetition','fold']).any()
    for col in ['roc_auc','average_precision']: assert w[col].between(0,1).all()
    rep=w.groupby(['dataset','model','pipeline','repetition'])[['roc_auc','average_precision']].mean()
    assert len(rep)==3600
    wide=rep.unstack('pipeline')
    rows=[]
    for (dataset,model),g in wide.groupby(level=['dataset','model']):
        for metric in ['roc_auc','average_precision']:
            for contrast,x in [('controlled_minus_correct',g[metric]['controlled_smote']-g[metric]['correct_smote']),('correct_minus_baseline',g[metric]['correct_smote']-g[metric]['baseline'])]:
                rows.append(dict(dataset=dataset,model=model,metric=metric,contrast=contrast,mean=x.mean(),sd=x.std(),median=x.median(),q25=x.quantile(.25),q75=x.quantile(.75)))
    pd.DataFrame(rows).to_csv(out/'real_world_variability.csv',index=False)
    rep.groupby(level=['dataset','model','pipeline']).agg(['mean','std','median']).to_csv(out/'real_world_absolute.csv')
    print('Validated auxiliary, sensitivity, reproduction and real-world raw results.')


if __name__ == '__main__':
    main()
