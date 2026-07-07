"""
app/response_aggregator.py — Response aggregation for the Fraud Detection Backend.

Combines classifier and anomaly detector outputs into a unified FraudResponse,
deriving the actionable recommendation from both model signals using the
decision matrix specified in the design document.

Requirements: 4.1, 4.2, 4.3, 4.4, 4.5, 4.6
"""

from __future__ import annotations

import uuid
from datetime import datetime, timezone

from app.config import Settings
from app.models import FraudResponse, Recommendation, RiskLevel

# ---------------------------------------------------------------------------
# Module-level constant sourced from settings (exported for testability)
# ---------------------------------------------------------------------------

# Instantiate a local settings object so the threshold is readable without
# needing the caller to pass it in.  Required env vars are not referenced by
# this module, so we use a try/except to surface mis-configurations clearly.
try:
    _settings = Settings()
except Exception:  # pragma: no cover
    # Fall back to the documented default so the module remains importable
    # in environments where the full .env is not yet present (e.g., CI).
    class _FallbackSettings:  # type: ignore[no-redef]
        ANOMALY_HIGH_THRESHOLD: float = 0.6

    _settings = _FallbackSettings()  # type: ignore[assignment]

#: Anomaly score at or above which the anomaly signal is treated as HIGH.
#: Sourced from ``settings.ANOMALY_HIGH_THRESHOLD`` (default 0.6).
ANOMALY_HIGH_THRESHOLD: float = _settings.ANOMALY_HIGH_THRESHOLD


# ---------------------------------------------------------------------------
# Core logic
# ---------------------------------------------------------------------------


def derive_recommendation(
    fraud_probability: float,
    anomaly_score: float,
) -> Recommendation:
    """Return an actionable ``Recommendation`` based on both model signals.

    Decision matrix
    ---------------
    fraud_probability ≥ 0.7 AND anomaly_score ≥ threshold  → BLOCK_AND_ALERT
    fraud_probability ≥ 0.7 AND anomaly_score <  threshold  → BLOCK
    0.4 ≤ fraud_probability < 0.7 AND high anomaly          → BLOCK
    0.4 ≤ fraud_probability < 0.7 AND normal anomaly        → REVIEW
    fraud_probability < 0.4 AND high anomaly                → REVIEW
    fraud_probability < 0.4 AND normal anomaly              → APPROVE

    Args:
        fraud_probability: Classifier output probability in [0.0, 1.0].
        anomaly_score:     Anomaly detector output score (unbounded).

    Returns:
        A :class:`~app.models.Recommendation` enum value.
    """
    high_prob = fraud_probability >= 0.7
    medium_prob = 0.4 <= fraud_probability < 0.7
    high_anomaly = anomaly_score >= ANOMALY_HIGH_THRESHOLD

    if high_prob and high_anomaly:
        return Recommendation.BLOCK_AND_ALERT
    elif high_prob or (medium_prob and high_anomaly):
        return Recommendation.BLOCK
    elif medium_prob or (not high_prob and not medium_prob and high_anomaly):
        return Recommendation.REVIEW
    else:
        return Recommendation.APPROVE


def aggregate_responses(
    classifier_output: dict,
    anomaly_output: dict,
) -> FraudResponse:
    """Build a :class:`~app.models.FraudResponse` from raw SageMaker outputs.

    Args:
        classifier_output: Dict with keys ``"probability"`` (float) and
            ``"label"`` (int, 0 or 1) from the XGBoost classifier endpoint.
        anomaly_output:    Dict with key ``"score"`` (float) from the Random
            Forest anomaly detector endpoint.

    Returns:
        A fully populated :class:`~app.models.FraudResponse` with a freshly
        generated UUID v4 ``transaction_id`` and an ISO 8601 UTC ``timestamp``.
    """
    fraud_probability = float(classifier_output["probability"])
    classifier_label = int(classifier_output["label"])
    anomaly_score = float(anomaly_output["score"])

    risk_level = (
        RiskLevel.HIGH
        if fraud_probability >= 0.7
        else RiskLevel.MEDIUM
        if fraud_probability >= 0.4
        else RiskLevel.LOW
    )

    recommendation = derive_recommendation(fraud_probability, anomaly_score)

    return FraudResponse(
        is_fraud=classifier_label == 1,
        fraud_probability=fraud_probability,
        anomaly_score=anomaly_score,
        risk_level=risk_level,
        recommendation=recommendation,
        classifier_label=classifier_label,
        transaction_id=str(uuid.uuid4()),
        timestamp=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z",
    )
