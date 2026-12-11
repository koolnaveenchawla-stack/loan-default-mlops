import pandas as pd
import pytest


@pytest.fixture
def make_row():
    def _make(**overrides):
        row = {
            'utilization': 0.3, 'age': 40, 'late_30_59': 0, 'debt_ratio': 0.3,
            'monthly_income': 5000.0, 'open_credit_lines': 5, 'late_90': 0,
            'real_estate_loans': 1, 'late_60_89': 0, 'dependents': 1.0,
        }
        row.update(overrides)
        return pd.DataFrame([row])
    return _make