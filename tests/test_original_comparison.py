import sys
from pathlib import Path
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
from prepare_original_results import convert
from compare_results import summarize, compare


@pytest.fixture
def records(tmp_path):
    frame = pd.DataFrame([(n, b, r, '' if (n,b)==(100,5) else 0.5, '' if (n,b)==(100,5) else 0.5 + b/1000) for n in (100,250,500,1000) for b in range(5,101,5) for r in range(100)], columns=['N','Balance','repetition','Correct','Incorrect'])
    path = tmp_path / 'original.csv'
    frame.to_csv(path, index=False)
    return frame, path


def test_checksum_rejection():
    with pytest.raises(ValueError, match='checksum'):
        convert(b'invalid')


@pytest.mark.parametrize('problem', ['missing', 'duplicate', 'invalid_score'])
def test_invalid_records(records, problem):
    frame, path = records
    if problem == 'missing':
        frame = frame.iloc[:-1]
    elif problem == 'duplicate':
        frame = pd.concat([frame, frame.iloc[:1]])
    else:
        frame.loc[100, 'Correct'] = 1.5
    frame.to_csv(path, index=False)
    with pytest.raises(ValueError):
        summarize(path)


def test_comparison(records):
    frame, path = records
    frame['error'] = ''
    frame.loc[(frame.N == 100) & (frame.Balance == 5), 'error'] = 'failed'
    other = path.with_name('reproduced.csv')
    frame.to_csv(other, index=False)
    merged, stats = compare(path, other)
    assert len(merged) == 79
    assert all(item['mae'] == 0 for item in stats.values())
