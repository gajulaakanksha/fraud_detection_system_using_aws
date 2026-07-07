"""
Pydantic v2 models for the Fraud Detection Backend.

Defines:
  - TransactionType enum
  - RiskLevel enum
  - Recommendation enum
  - TransactionInput model (inbound transaction payload)
  - FraudResponse model (unified fraud risk result)
"""

from enum import Enum

from pydantic import BaseModel, ConfigDict, field_validator


# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------


class TransactionType(str, Enum):
    """Supported PaySim transaction categories."""

    CASH_IN = "CASH_IN"
    CASH_OUT = "CASH_OUT"
    DEBIT = "DEBIT"
    PAYMENT = "PAYMENT"
    TRANSFER = "TRANSFER"


class RiskLevel(str, Enum):
    """Fraud risk tier derived from classifier probability."""

    LOW = "LOW"
    MEDIUM = "MEDIUM"
    HIGH = "HIGH"


class Recommendation(str, Enum):
    """Actionable recommendation combining both model signals."""

    APPROVE = "APPROVE"
    REVIEW = "REVIEW"
    BLOCK = "BLOCK"
    BLOCK_AND_ALERT = "BLOCK_AND_ALERT"


# ---------------------------------------------------------------------------
# TransactionInput
# ---------------------------------------------------------------------------


class TransactionInput(BaseModel):
    """Validates and represents a single financial transaction submitted for fraud evaluation.

    Requirements: 1.1, 1.2, 1.3, 1.4, 1.5
    """

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "step": 1,
                "type": "TRANSFER",
                "amount": 181.0,
                "oldbalanceOrg": 181.0,
                "newbalanceOrig": 0.0,
                "oldbalanceDest": 0.0,
                "newbalanceDest": 0.0,
            }
        }
    )

    step: int
    type: TransactionType
    amount: float
    oldbalanceOrg: float
    newbalanceOrig: float
    oldbalanceDest: float
    newbalanceDest: float

    @field_validator("amount")
    @classmethod
    def amount_must_be_positive(cls, v: float) -> float:
        """Reject non-positive amounts (Requirement 1.3)."""
        if v <= 0:
            raise ValueError("amount must be a positive number")
        return v


# ---------------------------------------------------------------------------
# FraudResponse
# ---------------------------------------------------------------------------


class FraudResponse(BaseModel):
    """Unified fraud risk result returned by the /predict and /batch-predict endpoints.

    Requirements: 4.1, 4.2, 4.3, 4.4, 4.5
    """

    is_fraud: bool
    fraud_probability: float  # [0.0, 1.0]
    anomaly_score: float
    risk_level: RiskLevel
    recommendation: Recommendation
    classifier_label: int  # 0 or 1
    transaction_id: str  # UUID v4
    timestamp: str  # ISO 8601 UTC
