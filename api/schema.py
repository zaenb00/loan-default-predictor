from pydantic import BaseModel, Field, field_validator
from typing import List, Optional

class BorrowerInput(BaseModel):
    """
    Single borrower's features for prediction.
    Field constraints mirror real-world valid ranges.
    """
    RevolvingUtilizationOfUnsecuredLines: float = Field(
        ..., ge=0.0, le=1.0,
        description="Credit card usage ratio (0.0 - 1.0)",
        example=0.35
    )
    age: int = Field(
        ..., ge=18, le=120,
        description="Borrower age in years",
        example=45
    )
    NumberOfTime3059DaysPastDueNotWorse: int = Field(
        ..., ge=0, le=10,
        alias="NumberOfTime30-59DaysPastDueNotWorse",
        description="Times 30-59 days late (capped at 10)",
        example=0
    )
    DebtRatio: float = Field(
        ..., ge=0.0, le=1.0,
        description="Monthly debt payments / monthly income",
        example=0.35
    )
    MonthlyIncome: float = Field(
        ..., ge=0.0,
        description="Monthly gross income in USD",
        example=5000.0
    )
    NumberOfOpenCreditLinesAndLoans: int = Field(
        ..., ge=0,
        description="Number of open credit lines and loans",
        example=8
    )
    NumberOfTimes90DaysLate: int = Field(
        ..., ge=0, le=10,
        description="Times 90+ days late (capped at 10)",
        example=0
    )
    NumberRealEstateLoansOrLines: int = Field(
        ..., ge=0,
        description="Number of mortgage / real estate loans",
        example=1
    )
    NumberOfTime6089DaysPastDueNotWorse: int = Field(
        ..., ge=0, le=10,
        alias="NumberOfTime60-89DaysPastDueNotWorse",
        description="Times 60-89 days late (capped at 10)",
        example=0
    )
    NumberOfDependents: int = Field(
        ..., ge=0, le=20,
        description="Number of dependents",
        example=2
    )

    @field_validator("MonthlyIncome")
    @classmethod
    def income_not_zero(cls, v):
        if v == 0:
            raise ValueError("MonthlyIncome cannot be zero — use a small positive value")
        return v

    model_config = {"populate_by_name": True}  # allow both alias and field name


class PredictionResponse(BaseModel):
    """What the API returns for a single prediction."""
    default_probability : float = Field(..., description="Probability of default (0-1)")
    default_prediction  : int   = Field(..., description="1 = likely default, 0 = likely safe")
    risk_tier           : str   = Field(..., description="LOW / MEDIUM / HIGH / CRITICAL")
    confidence          : str   = Field(..., description="Model confidence level")
    model_version       : str   = Field(..., description="Which model produced this")


class BatchInput(BaseModel):
    """Multiple borrowers in one request."""
    borrowers: List[BorrowerInput] = Field(
        ..., min_length=1, max_length=1000,
        description="List of borrowers (max 1000 per request)"
    )


class BatchPredictionResponse(BaseModel):
    """Batch prediction results."""
    predictions : List[PredictionResponse]
    total       : int
    high_risk_count : int


class HealthResponse(BaseModel):
    """Health check response."""
    status        : str
    model_loaded  : bool
    model_type    : str
    feature_count : int