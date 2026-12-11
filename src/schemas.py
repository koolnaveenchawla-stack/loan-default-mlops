from typing import Optional
from pydantic import BaseModel, Field


class Applicant(BaseModel):
    utilization: float = Field(ge=0, le=5, description='Revolving credit utilization')
    age: int = Field(ge=18, le=110)
    late_30_59: int = Field(ge=0, le=20)
    debt_ratio: float = Field(ge=0, le=10)
    monthly_income: Optional[float] = Field(default=None, ge=0)
    open_credit_lines: int = Field(ge=0, le=60)
    late_90: int = Field(ge=0, le=20)
    real_estate_loans: int = Field(ge=0, le=30)
    late_60_89: int = Field(ge=0, le=20)
    dependents: Optional[float] = Field(default=None, ge=0, le=20)


class Prediction(BaseModel):
    default_probability: float
    risk_band: str
    model_version: str
