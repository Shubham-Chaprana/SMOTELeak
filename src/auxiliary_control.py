"""Matched auxiliary-data control for the synthetic experiment."""
import os
for var in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[var] = '1'
import argparse
import hashlib
import json
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import t
from imblearn.over_sampling import SMOTE
from sklearn.model_selection import train_test_split
from reproduce_paper import generate_data, evaluate
from controlled_experiment import run_one, experiment_seed, save_checkpoint

ROOT = Path(__file__).resolve().parents[1]
KEY = ['N', 'Balance', 'repetition']


def auxiliary_training(X, y, train_idx, test_idx, seed, required):
    rng = np.random.default_rng(np.random.SeedSequence([seed, 8173]))
    pool = X.copy()
    pool[test_idx] = rng.uniform(-1, 1, size=(len(test_idx), X.shape[1]))
    # Preserve source row order and labels, replacing only held-out features.
    X_res, y_res = SMOTE(random_state=seed, k_neighbors=5).fit_resample(pool, y)
    selected = np.random.default_rng(seed).choice(len(X_res)-len(X), required, replace=False)
    return np.vstack((X[train_idx], X_res[len(X):][selected])), np.concatenate((y[train_idx], y_res[len(y):][selected]))


def task(key):
    n, balance, rep = key
    row = run_one(key)
    seed = experiment_seed(*key)
    X, y = generate_data(n, balance, seed)
    train, test = train_test_split(np.arange(len(y)), test_size=.2, random_state=seed, stratify=y)
    Xa, ya = auxiliary_training(X, y, train, test, seed, row['synthetic_per_pipeline'])
    assert len(Xa) == row['clean_train']
    assert np.array_equal(Xa[:len(train)], X[train])
    assert np.array_equal(ya[:len(train)], y[train])
    assert np.bincount(ya)[0] == np.bincount(ya)[1]
    row['auxiliary_smote'] = evaluate(Xa, X[test], ya, y[test])
    row['auxiliary_minus_correct'] = row['auxiliary_smote'] - row['correct_smote']
    row['contaminated_minus_auxiliary'] = row['contaminated_smote'] - row['auxiliary_smote']
    X_full, y_full = SMOTE(random_state=seed, k_neighbors=5).fit_resample(X, y)
    row['conventional_smote'] = evaluate(*train_test_split(
        X_full, y_full, test_size=.2, random_state=seed, stratify=y_full))
    row['conventional_minus_correct'] = row['conventional_smote'] - row['correct_smote']
    return row


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--pilot', action='store_true')
    p.add_argument('--workers', type=int, default=8)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    if a.workers < 1: p.error('workers must be positive')
    keys = [(n,b,r) for n in ([500] if a.pilot else [250,500,1000]) for b in [10,25,50,75,100] for r in range(10 if a.pilot else 100)]
    a.output.mkdir(parents=True, exist_ok=True)
    if any(a.output.iterdir()): p.error('use an empty output directory')
    archived = pd.read_csv(ROOT/'results/controlled/full/raw.csv', float_precision='round_trip').set_index(KEY)
    rows = []
    def collect(iterator):
        for row in iterator:
            rows.append(row)
            if len(rows)%10 == 0 or len(rows)==len(keys):
                save_checkpoint(rows, a.output/'raw.csv')
                print(f'{len(rows)}/{len(keys)}', flush=True)
    if a.workers == 1:
        collect(map(task, keys))
    else:
        with ProcessPoolExecutor(max_workers=a.workers, mp_context=mp.get_context('spawn')) as pool:
            collect(pool.map(task, keys))
    df = pd.DataFrame(rows).set_index(KEY).sort_index()
    old = archived.loc[df.index]
    cols = list(old.columns)
    exact = bool(np.array_equal(df[cols].to_numpy(), old.to_numpy()))
    max_diff = float(np.max(np.abs(df[cols].to_numpy()-old.to_numpy())))
    summary = []
    for (n,b), g in df.groupby(level=['N','Balance']):
        row = dict(N=n, Balance=b, repetitions=len(g))
        for col in ['baseline','correct_smote','contaminated_smote','auxiliary_smote','auxiliary_minus_correct','contaminated_minus_auxiliary','conventional_smote','conventional_minus_correct']:
            mean, sd = g[col].mean(), g[col].std()
            half = t.ppf(.975,len(g)-1)*sd/np.sqrt(len(g))
            row.update({col+'_mean':mean,col+'_sd':sd,col+'_ci_lower':mean-half,col+'_ci_upper':mean+half})
        summary.append(row)
    pd.DataFrame(summary).to_csv(a.output/'summary.csv',index=False)
    metadata = dict(pilot=a.pilot, workers=a.workers, comparisons=len(df), original_scores_exact=exact, original_max_absolute_difference=max_diff, script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    (a.output/'config.json').write_text(json.dumps(metadata,indent=2),encoding='utf-8')
    print(json.dumps(metadata,indent=2))
    print(pd.DataFrame(summary)[['N','Balance','auxiliary_smote_mean','auxiliary_minus_correct_mean','contaminated_minus_auxiliary_mean']].to_string(index=False))
    if max_diff > 1e-12: raise RuntimeError('Original results differ from archive; investigate before interpretation')

if __name__ == '__main__':
    mp.freeze_support()
    main()
