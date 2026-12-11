from fastapi.testclient import TestClient
from sqlalchemy import Case

from src.app import app

client = TestClient(app)

LOW_RISK = {
    'utilization': 0.05, 'age': 55, 'late_30_59': 0, 'debt_ratio': 0.2,
    'monthly_income': 9000, 'open_credit_lines': 8, 'late_90': 0,
    'real_estate_loans': 1, 'late_60_89': 0, 'dependents': 1,
}
HIGH_RISK = {
    'utilization': 1.5, 'age': 25, 'late_30_59': 5, 'debt_ratio': 2.0,
    'monthly_income': 1500, 'open_credit_lines': 2, 'late_90': 4,
    'real_estate_loans': 0, 'late_60_89': 3, 'dependents': 3,
}


# Test Case 1 
def test_health():
    r = client.get('/health')
    # status == 200 -> true 
    # response == ok 
    assert r.status_code == 200 and r.json() == {'status': 'ok'}


# Test Case 2 
def test_model_info_has_version():
    assert 'version' in client.get('/model-info').json()

# Test Case 3
def test_predict_schema_and_range():
    r = client.post('/predict', json=LOW_RISK)
    assert r.status_code == 200
    body = r.json()
    assert 0.0 <= body['default_probability'] <= 1.0
    assert body['risk_band'] in {'Low', 'Medium', 'High'}



# Test Case 4 
def test_invalid_age_rejected():
    r = client.post('/predict', json={**LOW_RISK, 'age': 5})
    assert r.status_code == 422

# Test Case 5 
def test_missing_field_rejected():
    bad = {k: v for k, v in LOW_RISK.items() if k != 'age'}
    assert client.post('/predict', json=bad).status_code == 422


# Test Case 6
def test_missing_income_is_allowed():
    r = client.post('/predict', json={**LOW_RISK, 'monthly_income': None})
    assert r.status_code == 200

# Test Case 7
def test_high_risk_scores_higher_than_low_risk():
    lo = client.post('/predict', json=LOW_RISK).json()['default_probability']
    hi = client.post('/predict', json=HIGH_RISK).json()['default_probability']
    assert hi > lo