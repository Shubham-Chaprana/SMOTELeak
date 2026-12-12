"""Source-aligned reimplementation of Demircioglu (2024), Figure 6.
Reference: https://github.com/aydindemircioglu/ResamplingBias/blob/main/simulation/simulation.py
"""
import os
for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[var] = "1"
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from imblearn.over_sampling import SMOTE
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.metrics import roc_auc_score


def generate_data(n_majority, balance, seed):
    rng = np.random.RandomState(seed)
    n_minority = int(n_majority * balance / 100)
    n = n_majority + n_minority
    X = np.vstack((rng.uniform(-1, 1, n), rng.uniform(-1, 1, n))).T
    y = np.array([0] * n_minority + [1] * n_majority)
    return X, y


def evaluate(X_train, X_test, y_train, y_test):
    model = SVC(kernel='rbf', gamma=50, C=500, random_state=42, probability=True)
    model.fit(X_train, y_train)
    return roc_auc_score(y_test, model.predict_proba(X_test)[:, 1])


def correct_pipeline(X, y):
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=.2, random_state=42)
    X_train, y_train = SMOTE(random_state=42, k_neighbors=5).fit_resample(X_train, y_train)
    return evaluate(X_train, X_test, y_train, y_test)


def incorrect_pipeline(X, y):
    X, y = SMOTE(random_state=42, k_neighbors=5).fit_resample(X, y)
    return evaluate(*train_test_split(X, y, test_size=.2, random_state=42))


def run_one(n, balance, rep):
    seed = int(np.random.SeedSequence([42, n, balance, rep]).generate_state(1)[0])
    X, y = generate_data(n, balance, seed)
    row = dict(N=n, Balance=balance, repetition=rep, seed=seed,
               Correct=np.nan, Incorrect=np.nan, error='')
    try:
        row['Correct'] = correct_pipeline(X, y)
        row['Incorrect'] = incorrect_pipeline(X, y)
        if not np.isfinite([row['Correct'], row['Incorrect']]).all():
            raise ValueError('Non-finite AUC')
    except ValueError as exc:
        row['error'] = str(exc)
    return row


KEY = ['N','Balance','repetition']
COLS = KEY + ['seed','Correct','Incorrect','error']

def task(key):
    return run_one(*key)

def save(rows, path):
    tmp = path.with_suffix('.tmp')
    pd.DataFrame(rows, columns=COLS).sort_values(KEY).to_csv(tmp,index=False)
    os.replace(tmp,path)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--workers',type=int,default=6)
    parser.add_argument('--pilot',action='store_true')
    parser.add_argument('--output', type=Path, help='Separate output directory for a fresh run')
    args = parser.parse_args()
    if args.workers < 1: parser.error('workers must be positive')
    sizes = [500] if args.pilot else [100,250,500,1000]
    balances = [10,25,50,100] if args.pilot else list(range(5,101,5))
    reps = 10 if args.pilot else 100
    expected = [(n,b,r) for n in sizes for b in balances for r in range(reps)]
    out = Path(__file__).resolve().parents[1]/'results'/'reproduction'/('pilot' if args.pilot else 'full')
    out = args.output or out
    out.mkdir(parents=True, exist_ok=True)
    path = out/'raw.csv'
    raw = pd.read_csv(path,keep_default_na=False,float_precision='round_trip') if path.exists() else pd.DataFrame(columns=COLS)
    if list(raw.columns)!=COLS: raise ValueError('Unexpected checkpoint columns')
    rows = raw.to_dict('records')
    done = set()
    allowed = set(expected)
    for row in rows:
        key = tuple(int(row[k]) for k in KEY)
        if key in done or key not in allowed: raise ValueError(f'Invalid or duplicate key: {key}')
        seed = int(np.random.SeedSequence([42,*key]).generate_state(1)[0])
        if int(row['seed']) != seed: raise ValueError(f'Seed mismatch: {key}')
        for k in ('Correct','Incorrect'):
            row[k] = float(row[k]) if row[k] != '' else np.nan
        if not row['error'] and not all(np.isfinite(row[k]) and 0<=row[k]<=1 for k in ('Correct','Incorrect')):
            raise ValueError(f'Invalid successful row: {key}')
        done.add(key)
    missing = [k for k in expected if k not in done]
    initial = len(rows)
    print(f'Preserved {initial}/{len(expected)} rows; remaining {len(missing)}; workers {args.workers}',flush=True)
    start = time.perf_counter()
    if not missing:
        print("Checkpoint complete; existing outputs preserved.")
        return
    if missing:
        from contextlib import nullcontext
        with (ProcessPoolExecutor(max_workers=args.workers, mp_context=get_context("spawn")) if args.workers > 1 else nullcontext()) as pool:
            for row in (pool.map(task,missing,chunksize=1) if pool else map(task,missing)):
                rows.append(row)
                count = len(rows)-initial
                if count%10==0 or count==len(missing):
                    save(rows,path)
                    elapsed = time.perf_counter()-start
                    eta = elapsed/count*(len(missing)-count)
                    print(f'{len(rows)}/{len(expected)}; ETA {eta/60:.1f} min',flush=True)
    save(rows,path)
    raw = pd.DataFrame(rows).sort_values(KEY)
    valid = raw[raw.error.eq('')].copy()
    valid['Inflation'] = valid.Incorrect-valid.Correct
    summary = valid.groupby(['N','Balance']).agg(successful=('Correct','size'),correct_mean=('Correct','mean'),correct_sd=('Correct','std'),incorrect_mean=('Incorrect','mean'),incorrect_sd=('Incorrect','std'),inflation_mean=('Inflation','mean'),inflation_sd=('Inflation','std')).reset_index()
    summary = raw.groupby(['N','Balance']).size().rename('attempted').reset_index().merge(summary,how='left')
    summary['successful'] = summary.successful.fillna(0).astype(int)
    summary['failed'] = summary.attempted-summary.successful
    summary.to_csv(out/'summary.csv',index=False)
    fig,ax=plt.subplots(figsize=(9,6))
    for n,group in summary.groupby('N'):
        line,=ax.plot(group.Balance,group.incorrect_mean,label=f'N={n}, incorrect')
        ax.plot(group.Balance,group.correct_mean,'--',color=line.get_color(),label=f'N={n}, correct')
    ax.set(xlabel='Balance (%)',ylabel='Mean ROC-AUC',ylim=(0,1))
    ax.legend(); fig.tight_layout(); fig.savefig(out/'simulation.png',dpi=300); plt.close(fig)
    metadata=dict(sizes=sizes,balances=balances,repetitions=reps,attempted=len(raw),successful=len(valid),failed=len(raw)-len(valid),resumed_from_rows=initial,workers=args.workers,resume_elapsed_seconds=time.perf_counter()-start)
    (out/'config.json').write_text(json.dumps(metadata,indent=2),encoding='utf-8')
    print(summary.to_string(index=False)); print(metadata)

if __name__=='__main__':
    main()
