from contextlib import asynccontextmanager
from pathlib import Path
from typing import Dict

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

BASE_DIR = Path(__file__).resolve().parent

FEATURE_ORDER = [
    "RevolvingUtilizationOfUnsecuredLines",
    "age",
    "NumberOfTime30-59DaysPastDueNotWorse",
    "DebtRatio",
    "MonthlyIncome",
    "NumberOfOpenCreditLinesAndLoans",
    "NumberOfTimes90DaysLate",
    "NumberRealEstateLoansOrLines",
    "NumberOfTime60-89DaysPastDueNotWorse",
    "NumberOfDependents",
    "TotalLate",
    "IsRetired",
    "MonthlyBalance",
]

# Exact IQR bounds from CodeAlpha_Credit Scoring Model.py
INCOME_LOWER, INCOME_UPPER = -1342.50, 12645.50
AGE_LOWER, AGE_UPPER = 8.00, 96.00


@asynccontextmanager
async def lifespan(app: FastAPI):
    model_path = BASE_DIR / "best_model_XGBoost.pkl"
    scaler_path = BASE_DIR / "Scaler.pkl"

    if not model_path.exists():
        raise FileNotFoundError(f"Model file not found: {model_path}")
    if not scaler_path.exists():
        raise FileNotFoundError(f"Scaler file not found: {scaler_path}")

    app.state.model = joblib.load(model_path)
    app.state.scaler = joblib.load(scaler_path)
    yield


app = FastAPI(
    title="Credit Card Scoring API",
    description=(
        "Predicts the probability of Serious Delinquency (loan default) within 2 years "
        "using a tuned XGBoost model."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

# Allows a separate frontend (e.g., Streamlit or portfolio site) to call this API
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


class CreditApplicant(BaseModel):
    revolving_utilization: float = Field(
        ...,
        ge=0.0,
        description="Credit balance / total credit limit ratio (capped at 2.0).",
        examples=[0.25],
    )
    age: int = Field(
        ...,
        ge=18,
        le=120,
        description="Applicant age in years (IQR-capped to [8, 96]).",
        examples=[35],
    )
    monthly_income: float = Field(
        ...,
        ge=0.0,
        description="Gross monthly income in USD (IQR-capped at 12,645.50).",
        examples=[5000.0],
    )
    debt_ratio: float = Field(
        ...,
        ge=0.0,
        description="Monthly debt payments divided by gross monthly income (capped at 1.5).",
        examples=[0.30],
    )
    open_credit_lines: int = Field(
        ...,
        ge=0,
        description="Number of open credit lines and installment loans.",
        examples=[6],
    )
    real_estate_loans: int = Field(
        ...,
        ge=0,
        description="Number of mortgage/real estate loans or lines (capped at 10).",
        examples=[1],
    )
    dependents: int = Field(
        ...,
        ge=0,
        description="Number of dependents excluding the applicant (capped at 10).",
        examples=[0],
    )
    past_due_30_59: int = Field(
        ...,
        ge=0,
        description="Times 30-59 days past due in last 2 years (capped at 10).",
        examples=[0],
    )
    past_due_60_89: int = Field(
        ...,
        ge=0,
        description="Times 60-89 days past due in last 2 years (capped at 10).",
        examples=[0],
    )
    past_due_90: int = Field(
        ...,
        ge=0,
        description="Times 90+ days late (capped at 10).",
        examples=[0],
    )


class PredictionResponse(BaseModel):
    predicted_class: int
    risk_label: str
    default_probability: float
    repayment_probability: float
    threshold_used: float
    engineered_features: Dict[str, float | int]


def preprocess_input(applicant: CreditApplicant, scaler) -> tuple[pd.DataFrame, dict]:
    # 1. Domain clipping
    revolving = float(np.clip(applicant.revolving_utilization, 0.0, 2.0))
    debt_ratio = float(np.clip(applicant.debt_ratio, 0.0, 1.5))
    real_estate = float(np.clip(applicant.real_estate_loans, 0, 10))
    dependents = float(np.clip(applicant.dependents, 0, 10))
    past_30_59 = float(np.clip(applicant.past_due_30_59, 0, 10))
    past_60_89 = float(np.clip(applicant.past_due_60_89, 0, 10))
    past_90 = float(np.clip(applicant.past_due_90, 0, 10))
    open_lines = float(applicant.open_credit_lines)

    # 2. IQR capping using training bounds
    monthly_income = float(np.clip(applicant.monthly_income, INCOME_LOWER, INCOME_UPPER))
    age = float(np.clip(applicant.age, AGE_LOWER, AGE_UPPER))

    # 3. Feature engineering (BEFORE log1p, matching training)
    total_late = past_30_59 + past_60_89 + past_90
    is_retired = 1 if age > 65 else 0
    monthly_balance = monthly_income - (monthly_income * debt_ratio)

    engineered = {
        "TotalLate": int(total_late),
        "IsRetired": int(is_retired),
        "MonthlyBalance": round(monthly_balance, 2),
    }

    # 4. Log1p transformation on skewed columns
    row = {
        "RevolvingUtilizationOfUnsecuredLines": np.log1p(revolving),
        "age": age,
        "NumberOfTime30-59DaysPastDueNotWorse": past_30_59,
        "DebtRatio": np.log1p(debt_ratio),
        "MonthlyIncome": np.log1p(monthly_income),
        "NumberOfOpenCreditLinesAndLoans": np.log1p(open_lines),
        "NumberOfTimes90DaysLate": past_90,
        "NumberRealEstateLoansOrLines": real_estate,
        "NumberOfTime60-89DaysPastDueNotWorse": past_60_89,
        "NumberOfDependents": dependents,
        "TotalLate": total_late,
        "IsRetired": is_retired,
        "MonthlyBalance": monthly_balance,
    }

    df = pd.DataFrame([row])[FEATURE_ORDER]
    if hasattr(scaler, "feature_names_in_"):
        df = df[list(scaler.feature_names_in_)]

    return df, engineered


@app.get("/")
def root():
    return {
        "message": "Credit Card Scoring API is running",
        "docs": "/docs",
        "health": "/health",
    }


@app.get("/health")
def health_check():
    loaded = hasattr(app.state, "model") and hasattr(app.state, "scaler")
    return {"status": "ok" if loaded else "artifacts_missing", "model_loaded": loaded}


@app.post("/predict", response_model=PredictionResponse)
def predict_credit_risk(
    applicant: CreditApplicant,
    threshold: float = Query(
        default=0.50,
        gt=0.0,
        lt=1.0,
        description="Probability threshold to classify as High Risk (class 1).",
    ),
):
    model = getattr(app.state, "model", None)
    scaler = getattr(app.state, "scaler", None)

    if model is None or scaler is None:
        raise HTTPException(status_code=503, detail="Model or scaler not loaded.")

    try:
        processed_df, engineered = preprocess_input(applicant, scaler)
        scaled_input = scaler.transform(processed_df)
        proba = model.predict_proba(scaled_input)[0]
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Prediction failed: {exc}") from exc

    repayment_prob = float(proba[0])
    default_prob = float(proba[1])
    predicted_class = 1 if default_prob >= threshold else 0

    return PredictionResponse(
        predicted_class=predicted_class,
        risk_label="High Risk (Default)" if predicted_class == 1 else "Low Risk (Creditworthy)",
        default_probability=round(default_prob, 4),
        repayment_probability=round(repayment_prob, 4),
        threshold_used=threshold,
        engineered_features=engineered,
    )
