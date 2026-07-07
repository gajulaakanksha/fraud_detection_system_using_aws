"""
app/routes/predict.py — POST /predict endpoint.

Responsibilities:
  - Validate TransactionInput (Pydantic, Requirement 1)
  - Enforce authentication via verify_auth dependency (Requirement 6.4)
  - Build CSV payload and concurrently invoke both SageMaker endpoints
    using asyncio.gather (Requirements 3.1, 3.2)
  - Aggregate results into a FraudResponse and return HTTP 200 (Requirements 3.3, 4.x)
  - Map asyncio.TimeoutError → HTTP 504 (Requirement 3.6)
  - Map SageMakerUnavailableError → HTTP 502 (Requirements 3.4, 3.5)
  - Fire-and-forget S3 logging when S3_LOG_BUCKET is set (Requirement 10.5)
"""

from __future__ import annotations

import asyncio
import logging
from datetime import datetime, timezone

from fastapi import APIRouter, Depends, Request
from fastapi.responses import JSONResponse

from app.auth import verify_auth
from app.config import Settings
from app.limiter import limiter
from app.models import FraudResponse, TransactionInput
from app.payload_builder import build_csv_payload
from app.response_aggregator import aggregate_responses
from app.sagemaker_client import SageMakerClient, SageMakerUnavailableError

# Optional S3 logger — imported only if the module exists (task 12 is future work).
try:
    from app.request_logger import log_to_s3  # type: ignore[import]
    _HAS_S3_LOGGER = True
except ImportError:
    _HAS_S3_LOGGER = False

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Module-level singletons
# ---------------------------------------------------------------------------

settings = Settings()
_sagemaker_client = SageMakerClient(region=settings.AWS_REGION)

# ---------------------------------------------------------------------------
# Router
# ---------------------------------------------------------------------------

router = APIRouter()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _error_response(status_code: int, message: str) -> dict:
    """Build the structured error body required by Requirement 10.1."""
    return {
        "error": message,
        "status_code": status_code,
        "timestamp": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
    }


# ---------------------------------------------------------------------------
# POST /predict
# ---------------------------------------------------------------------------


@router.post(
    "/predict",
    response_model=FraudResponse,
    tags=["Predict"],
    summary="Predict fraud risk for a single transaction",
)
@limiter.limit("100/minute")
async def predict(
    transaction: TransactionInput,
    request: Request,
    _auth: None = Depends(verify_auth),
) -> JSONResponse | FraudResponse:
    """Invoke both SageMaker endpoints concurrently and return a FraudResponse.

    Requirements: 3.1–3.6, 4.1–4.5, 6.4
    """
    csv_payload = build_csv_payload(transaction)

    try:
        classifier_result, anomaly_result = await asyncio.wait_for(
            asyncio.gather(
                _sagemaker_client.invoke(
                    settings.CLASSIFIER_ENDPOINT, csv_payload, "classifier"
                ),
                _sagemaker_client.invoke(
                    settings.ANOMALY_ENDPOINT, csv_payload, "anomaly"
                ),
            ),
            timeout=10.0,
        )
    except asyncio.TimeoutError:
        logger.error(
            "SageMaker invocation timed out for request path=%s", request.url.path
        )
        return JSONResponse(
            status_code=504,
            content=_error_response(504, "SageMaker invocation timed out"),
        )
    except SageMakerUnavailableError as exc:
        logger.error(
            "SageMaker unavailable: %s (path=%s)", exc, request.url.path
        )
        return JSONResponse(
            status_code=502,
            content=_error_response(502, str(exc)),
        )

    fraud_response: FraudResponse = aggregate_responses(classifier_result, anomaly_result)

    # ── Fire-and-forget S3 logging ────────────────────────────────────────────
    if settings.S3_LOG_BUCKET and _HAS_S3_LOGGER:
        log_payload = {
            "method": request.method,
            "path": str(request.url.path),
            "client_ip": request.client.host if request.client else None,
            "request_body": transaction.model_dump(),
            "response_body": fraud_response.model_dump(),
        }
        asyncio.create_task(
            log_to_s3(settings.S3_LOG_BUCKET, "logs", log_payload)
        )

    return fraud_response
