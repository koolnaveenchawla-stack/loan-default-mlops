import json
import os
from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI
from mangum import Mangum

from src.schemas import Applicant, Prediction

MODEL_DIR = Path(os.getenv('MODEL_DIR', 'model_artifact'))

# Loaded ONCE when the process starts (reused across warm Lambda invocations)
# model deserialise 
model = joblib.load(MODEL_DIR / 'model.joblib')
meta = json.loads((MODEL_DIR / 'metadata.json').read_text())

app = FastAPI(title='Loan Default Risk API', version=str(meta['version']))


def to_band(p: float) -> str:
    if p < meta['low_threshold']:
        return 'Low'
    if p < meta['high_threshold']:
        return 'Medium'
    return 'High'


@app.get('/health')
def health():
    return {'status': 'ok'}


@app.get('/model-info')
def model_info():
    return {'name': meta['name'], 'version': str(meta['version']), 'run_id': meta['run_id']}


@app.post('/predict', response_model=Prediction)
def predict(applicant: Applicant):
    row = pd.DataFrame([applicant.model_dump()])[meta['features']]
    p = float(model.predict_proba(row)[0, 1])
    return Prediction(
        default_probability=round(p, 4),
        risk_band=to_band(p),
        model_version=str(meta['version']),
    )


# AWS Lambda entry point (Mangum translates Lambda events into ASGI requests)
handler = Mangum(app, lifespan='off')