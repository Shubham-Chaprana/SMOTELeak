import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
import reproduce_paper as r
import numpy as np
from concurrent.futures import ProcessPoolExecutor

def test_data():
    x,y=r.generate_data(100,10,42)
    assert x.shape==(110,2)
    assert np.bincount(y).tolist()==[10,100]
    assert np.array_equal(x,r.generate_data(100,10,42)[0])

def test_parallel_matches_sequential():
    keys=[(100,50,0),(100,100,1)]
    expected=list(map(r.task,keys))
    with ProcessPoolExecutor(max_workers=2, mp_context=r.get_context("spawn")) as pool:
        actual=list(pool.map(r.task,keys))
    assert actual==expected
    assert all(not row['error'] for row in actual)

def test_expected_failure():
    assert r.run_one(100,5,0)['error']
