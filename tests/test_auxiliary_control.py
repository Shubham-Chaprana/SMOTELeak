import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src'))
import numpy as np
from auxiliary_control import auxiliary_training, task
from reproduce_paper import generate_data
from sklearn.model_selection import train_test_split


def test_auxiliary_does_not_use_test_features():
    X,y = generate_data(250,10,42)
    train,test = train_test_split(np.arange(len(y)),test_size=.2,random_state=42,stratify=y)
    required = int(abs(np.diff(np.bincount(y[train]))[0]))
    a,b = auxiliary_training(X,y,train,test,42,required)
    modified = X.copy(); modified[test] = 999
    c,d = auxiliary_training(modified,y,train,test,42,required)
    np.testing.assert_array_equal(a,c)
    np.testing.assert_array_equal(b,d)
    np.testing.assert_array_equal(a[:len(train)],X[train])
    assert len(a)==len(train)+required
    assert np.bincount(b)[0]==np.bincount(b)[1]


def test_balanced():
    row = task((250,100,0))
    assert row['auxiliary_smote']==row['correct_smote']==row['contaminated_smote']==row['baseline']

def test_conventional_balanced():
    row = task((250,100,0))
    assert row["conventional_smote"] == row["baseline"]

def test_article_configuration():
    from parameter_sensitivity import task as article_task
    row = article_task((250,25,0))
    assert 0 <= row["Correct"] <= 1
    assert 0 <= row["Incorrect"] <= 1
