import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sklearn.metrics import roc_auc_score

from src.app import app

MODEL_DIR = Path('model_artifact')
model = joblib.load(MODEL_DIR / 'model.joblib')
FEATURES = json.loads((MODEL_DIR / 'metadata.json').read_text())['features']
MIN_AUC = 0.80  # set this from your own baseline, minus a small margin


def score(df):
    return float(model.predict_proba(df[FEATURES])[0, 1])

# Test Case 1
def test_worse_payment_history_does_not_lower_risk(make_row):
    good = score(make_row())
    bad = score(make_row(late_90=3, late_60_89=2, late_30_59=2))
    assert bad >= good


def test_extreme_utilization_does_not_lower_risk(make_row):
    assert score(make_row(utilization=1.5)) >= score(make_row(utilization=0.05))


def test_missing_optional_fields_are_handled(make_row):
    p = score(make_row(monthly_income=np.nan, dependents=np.nan))
    assert 0.0 <= p <= 1.0


def test_api_matches_direct_pipeline(make_row):
    row = make_row(age=33, late_90=1)
    direct = score(row)
    payload = json.loads(row.to_json(orient='records'))[0]
    api = TestClient(app).post('/predict', json=payload).json()['default_probability']
    assert abs(api - direct) < 1e-4


@pytest.mark.skipif(not Path('data/processed/test.csv').exists(),
                    reason='test data is not available in CI')
def test_minimum_quality_on_holdout():
    df = pd.read_csv('data/processed/test.csv')
    p = model.predict_proba(df[FEATURES])[:, 1]
    assert roc_auc_score(df['default'], p) > MIN_AUC