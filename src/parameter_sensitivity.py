"""Article-stated SVC sensitivity on a predefined subset of reproduction trials."""
import os
for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[var] = "1"
import argparse
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.svm import SVC
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from imblearn.over_sampling import SMOTE
from reproduce_paper import generate_data, save

ROOT = Path(__file__).resolve().parents[1]

def score(X_train, X_test, y_train, y_test):
    model = SVC(kernel="rbf", C=50, gamma=500, random_state=42, probability=True)
    model.fit(X_train, y_train)
    return roc_auc_score(y_test, model.predict_proba(X_test)[:, 1])

def task(key):
    n, b, rep = key
    seed = int(np.random.SeedSequence([42, n, b, rep]).generate_state(1)[0])
    X, y = generate_data(n, b, seed)
    a, c, d, e = train_test_split(X, y, test_size=.2, random_state=42)
    a, d = SMOTE(random_state=42, k_neighbors=5).fit_resample(a, d)
    correct = score(a, c, d, e)
    X, y = SMOTE(random_state=42, k_neighbors=5).fit_resample(X, y)
    incorrect = score(*train_test_split(X, y, test_size=.2, random_state=42))
    return dict(N=n, Balance=b, repetition=rep, seed=seed,
                Correct=correct, Incorrect=incorrect, error="")

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pilot", action="store_true")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    if a.workers < 1: p.error("workers must be positive")
    keys = [(n,b,r) for n in ([500] if a.pilot else [100,250,500,1000])
            for b in [10,25,50,75,100] for r in range(10 if a.pilot else 100)]
    # N=100, B=10 may have fewer than six minority training observations.
    archive = pd.read_csv(ROOT/"results/reproduction/full/raw.csv", keep_default_na=False)
    old = archive.set_index(["N","Balance","repetition"]).loc[keys].reset_index()
    keys = [tuple(x) for x in old.loc[old.error.eq(""), ["N","Balance","repetition"]].to_numpy()]
    a.output.mkdir(parents=True, exist_ok=True)
    if any(a.output.iterdir()): p.error("use an empty output directory")
    rows = []
    def collect(iterator):
        for row in iterator:
            rows.append(row)
            if len(rows)%10 == 0 or len(rows)==len(keys):
                save(rows, a.output/"raw.csv")
                print(f"{len(rows)}/{len(keys)}", flush=True)
    if a.workers == 1:
        collect(map(task, keys))
    else:
        with ProcessPoolExecutor(max_workers=a.workers, mp_context=get_context("spawn")) as pool:
            collect(pool.map(task, keys))
    df = pd.DataFrame(rows).merge(old, on=["N","Balance","repetition","seed"], suffixes=("_article","_archive"), validate="one_to_one")
    assert len(df) == len(rows) == len(keys)
    assert df.error_article.eq("").all()
    assert df.error_archive.eq("").all()
    for suffix in ("article","archive"):
        df["Correct_"+suffix] = pd.to_numeric(
            df["Correct_"+suffix], errors="raise"
        )
        df["Incorrect_"+suffix] = pd.to_numeric(
            df["Incorrect_"+suffix], errors="raise"
        )
        df["inflation_"+suffix] = (
            df["Incorrect_"+suffix] - df["Correct_"+suffix]
        )
    df["inflation_difference"] = df.inflation_article-df.inflation_archive
    summary = df.groupby(["N","Balance"])[["Correct_article","Incorrect_article","Correct_archive","Incorrect_archive","inflation_article","inflation_archive","inflation_difference"]].agg(["mean","std"])
    summary.columns = ["_".join(c) for c in summary.columns]
    summary.to_csv(a.output/"summary.csv")
    print(summary.to_string())

if __name__ == "__main__":
    main()
