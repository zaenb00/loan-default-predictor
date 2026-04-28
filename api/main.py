# api/main.py
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from contextlib import asynccontextmanager
import time

from api.schema import (
    BorrowerInput, PredictionResponse,
    BatchInput, BatchPredictionResponse,
    HealthResponse
)
from api.model_loader import loader
from src.preprocess import engineer_features, impute_missing


# STARTUP / SHUTDOWN
@asynccontextmanager
async def lifespan(app: FastAPI):
    # Runs on startup — load model into memory
    loader.load()
    yield
    # Runs on shutdown (cleanup if needed)
    print("🛑 Shutting down API")


# APP INIT
app = FastAPI(
    title       = "Loan Default Prediction API",
    description = """
Predicts the probability that a borrower will be 90+ days
past due on a loan within the next 2 years.

**Risk tiers:**
- 🟢 LOW      — probability < 0.10
- 🟡 MEDIUM   — probability 0.10–0.25
- 🔴 HIGH     — probability 0.25–0.50
- ⛔ CRITICAL  — probability > 0.50
    """,
    version     = "1.0.0",
    lifespan    = lifespan
)

# Allow Streamlit (port 8501) to call this API (port 8000)
app.add_middleware(
    CORSMiddleware,
    allow_origins     = ["*"],
    allow_methods     = ["*"],
    allow_headers     = ["*"],
)


# HELPERS
THRESHOLD = 0.3   # lower than 0.5 because recall matters more in lending

def get_risk_tier(prob: float) -> str:
    if prob < 0.10: return "LOW"
    if prob < 0.25: return "MEDIUM"
    if prob < 0.50: return "HIGH"
    return "CRITICAL"

def get_confidence(prob: float) -> str:
    dist_from_boundary = abs(prob - THRESHOLD)
    if dist_from_boundary > 0.25: return "HIGH"
    if dist_from_boundary > 0.10: return "MEDIUM"
    return "LOW"


def borrower_to_df(borrower: BorrowerInput) -> pd.DataFrame:
    """Convert a single BorrowerInput into a DataFrame the model expects."""
    raw = {
        "RevolvingUtilizationOfUnsecuredLines"  : borrower.RevolvingUtilizationOfUnsecuredLines,
        "age"                                    : borrower.age,
        "NumberOfTime30-59DaysPastDueNotWorse"   : borrower.NumberOfTime3059DaysPastDueNotWorse,
        "DebtRatio"                              : borrower.DebtRatio,
        "MonthlyIncome"                          : borrower.MonthlyIncome,
        "NumberOfOpenCreditLinesAndLoans"         : borrower.NumberOfOpenCreditLinesAndLoans,
        "NumberOfTimes90DaysLate"                : borrower.NumberOfTimes90DaysLate,
        "NumberRealEstateLoansOrLines"            : borrower.NumberRealEstateLoansOrLines,
        "NumberOfTime60-89DaysPastDueNotWorse"   : borrower.NumberOfTime6089DaysPastDueNotWorse,
        "NumberOfDependents"                     : borrower.NumberOfDependents,
    }
    return pd.DataFrame([raw])


def preprocess_and_predict(df: pd.DataFrame) -> np.ndarray:
    """
    Run the same preprocessing pipeline used during training,
    then return default probabilities.
    """
    # Feature engineering (same functions from src/preprocess.py)
    df = engineer_features(df)

    # Align columns to exactly what the model was trained on
    for col in loader.feature_names:
        if col not in df.columns:
            df[col] = 0  # fill any missing engineered features

    df = df[loader.feature_names]  # enforce exact column order

    # Scale
    X_scaled = loader.scaler.transform(df)

    # Predict probability of default (class 1)
    probabilities = loader.model.predict_proba(X_scaled)[:, 1]
    return probabilities


# ROUTES
@app.get("/", tags=["Root"])
def root():
    return {
        "message": "Loan Default Prediction API",
        "docs"   : "/docs",
        "health" : "/health"
    }


@app.get("/health", response_model=HealthResponse, tags=["Monitoring"])
def health_check():
    """
    Health check — call this to verify the API and model are ready.
    Use this in Docker healthchecks and monitoring dashboards.
    """
    return HealthResponse(
        status        = "healthy" if loader.is_ready() else "loading",
        model_loaded  = loader.is_ready(),
        model_type    = loader.model_type or "not loaded",
        feature_count = len(loader.feature_names) if loader.feature_names else 0
    )


@app.post("/predict", response_model=PredictionResponse, tags=["Prediction"])
def predict(borrower: BorrowerInput):
    """
    Predict default probability for a single borrower.

    Returns probability, binary prediction, and risk tier.
    Threshold is set to 0.3 (prioritises recall over precision)
    because missing a default is more costly than a false alarm.
    """
    if not loader.is_ready():
        raise HTTPException(status_code=503, detail="Model not loaded yet, try again shortly")

    try:
        df    = borrower_to_df(borrower)
        proba = preprocess_and_predict(df)[0]

        return PredictionResponse(
            default_probability = round(float(proba), 4),
            default_prediction  = int(proba >= THRESHOLD),
            risk_tier           = get_risk_tier(proba),
            confidence          = get_confidence(proba),
            model_version       = loader.model_type
        )

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction failed: {str(e)}")


@app.post("/predict/batch", response_model=BatchPredictionResponse, tags=["Prediction"])
def predict_batch(payload: BatchInput):
    """
    Predict for multiple borrowers in a single request.
    More efficient than calling /predict in a loop.
    Max 1000 borrowers per request.
    """
    if not loader.is_ready():
        raise HTTPException(status_code=503, detail="Model not loaded yet")

    try:
        # Stack all borrowers into one DataFrame — one scaler.transform() call
        df = pd.concat(
            [borrower_to_df(b) for b in payload.borrowers],
            ignore_index=True
        )
        probas = preprocess_and_predict(df)

        predictions = [
            PredictionResponse(
                default_probability = round(float(p), 4),
                default_prediction  = int(p >= THRESHOLD),
                risk_tier           = get_risk_tier(p),
                confidence          = get_confidence(p),
                model_version       = loader.model_type
            )
            for p in probas
        ]

        high_risk = sum(1 for p in predictions if p.risk_tier in ("HIGH", "CRITICAL"))

        return BatchPredictionResponse(
            predictions     = predictions,
            total           = len(predictions),
            high_risk_count = high_risk
        )

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Batch prediction failed: {str(e)}")


@app.get("/model/info", tags=["Monitoring"])
def model_info():
    """Returns model metadata — useful for audit trails."""
    if not loader.is_ready():
        raise HTTPException(status_code=503, detail="Model not loaded")

    return {
        "model_type"    : loader.model_type,
        "features"      : loader.feature_names,
        "feature_count" : len(loader.feature_names),
        "threshold"     : THRESHOLD,
        "risk_tiers"    : {
            "LOW"     : "< 10% default probability",
            "MEDIUM"  : "10–25% default probability",
            "HIGH"    : "25–50% default probability",
            "CRITICAL": "> 50% default probability"
        }
    }