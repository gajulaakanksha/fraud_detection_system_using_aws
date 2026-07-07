"""
app/routes/batch_predict.py — POST /batch-predict endpoint.

Responsibilities:
  - Accept a multipart/form-data CSV file upload (Requirement 9.1)
  - Reject files larger than 10 MB with HTTP 400 (Requirement 9.6)
  - Parse CSV rows using field order from Requirement 2 (Requirement 9.2)
  - For each valid row: invoke both SageMaker endpoints concurrently (Requirement 9.3)
  - For invalid rows: include an error object at that position (Requirement 9.4)
  - Return HTTP 400 with descriptive message if file is not valid CSV (Requirement 9.5)
  - Enforce authentication via verify_auth dependency (Requirement 6.4)
  - Apply rate limit of 10/minute (Requirement 8.2)
  - Return JSON array preserving row order (Requirement 9.3)
"""

import asyncio
import csv
import io
import logging
from datetime import datetime, timezone
from typing import Any, List, Union

from fastapi import APIRouter, Depends, File, HTTPException, Request, UploadFile
from fastapi.responses import JSONResponse
from pydantic import ValidationError as PydanticValidationError

from app.auth import verify_auth
from app.config import Settings
from app.limiter import limiter
from app.models import FraudResponse, TransactionInput
from app.payload_builder import REVERSE_TYPE_ENCODING, build_csv_payload
from app.response_aggregator import aggregate_responses
from app.sagemaker_client import SageMakerClient, SageMakerUnavailableError

# Optional S3 logger — imported only if the module exists.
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

# Maximum accepted file size: 10 MB
_MAX_FILE_SIZE: int = 10 * 1024 * 1024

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


def _parse_csv_row(row: list[str], idx: int) -> TransactionInput:
    """Parse a pre-split CSV row (list of strings) into a TransactionInput.

    Field order (from Requirement 2):
      0 — step            (int)
      1 — type_encoded    (int, mapped via REVERSE_TYPE_ENCODING)
      2 — amount          (float)
      3 — oldbalanceOrg   (float)
      4 — newbalanceOrig  (float)
      5 — oldbalanceDest  (float)
      6 — newbalanceDest  (float)

    Raises:
        ValueError: if the row does not contain exactly 7 fields or type code
                    is not a recognised integer in REVERSE_TYPE_ENCODING.
        ValidationError: if Pydantic validation fails on the constructed object.
    """
    if len(row) != 7:
        raise ValueError(
            f"Row {idx}: expected 7 fields, got {len(row)}"
        )

    type_code = int(row[1])
    if type_code not in REVERSE_TYPE_ENCODING:
        raise ValueError(
            f"Row {idx}: unknown type code {type_code!r}; "
            f"valid codes are {sorted(REVERSE_TYPE_ENCODING)}"
        )

    return TransactionInput(
        step=int(row[0]),
        type=REVERSE_TYPE_ENCODING[type_code],
        amount=float(row[2]),
        oldbalanceOrg=float(row[3]),
        newbalanceOrig=float(row[4]),
        oldbalanceDest=float(row[5]),
        newbalanceDest=float(row[6]),
    )


async def _predict_single(tx: TransactionInput) -> FraudResponse:
    """Invoke both SageMaker endpoints concurrently and aggregate the result.

    Mirrors the logic in POST /predict.

    Raises:
        asyncio.TimeoutError: if invocation exceeds 10 seconds.
        SageMakerUnavailableError: if either endpoint returns a non-200 status.
    """
    csv_payload = build_csv_payload(tx)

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

    return aggregate_responses(classifier_result, anomaly_result)


# ---------------------------------------------------------------------------
# BatchProcessor
# ---------------------------------------------------------------------------


async def process_batch(
    file: UploadFile,
) -> list[FraudResponse | dict]:
    """Read and process a CSV UploadFile row by row.

    - Files larger than 10 MB are rejected immediately with HTTP 400.
    - Each valid row is sent to both SageMaker endpoints and a FraudResponse
      is appended to the result list.
    - Rows that fail validation produce an error dict at that list position.
    - Processing continues for remaining rows even after a per-row error.

    Requirements: 9.2, 9.3, 9.4, 9.6

    Returns:
        A list preserving the original row order, containing FraudResponse
        objects for valid rows and error dicts for invalid rows.

    Raises:
        HTTPException(400): If the file exceeds 10 MB or is not valid CSV.
    """
    # ── 10 MB guard (Requirement 9.6) ─────────────────────────────────────────
    # file.size is populated by FastAPI from the Content-Length header when
    # available; fall back to reading and checking length manually.
    content: bytes = await file.read()
    if len(content) > _MAX_FILE_SIZE:
        raise HTTPException(
            status_code=400,
            detail="File exceeds 10 MB limit",
        )

    # ── CSV parsing (Requirement 9.2, 9.5) ────────────────────────────────────
    try:
        text = content.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise HTTPException(
            status_code=400,
            detail=f"File encoding error: {exc}",
        ) from exc

    try:
        reader = csv.reader(io.StringIO(text))
        rows: list[list[str]] = list(reader)
    except csv.Error as exc:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid CSV: {exc}",
        ) from exc

    if not rows:
        # Empty file is technically valid CSV; return empty array.
        return []

    # ── Row-by-row processing (Requirements 9.3, 9.4) ─────────────────────────
    results: list[Any] = []

    for idx, row in enumerate(rows):
        # Skip completely blank rows (e.g., trailing newline produces [""])
        if row == [] or row == [""]:
            continue

        try:
            tx = _parse_csv_row(row, idx)
            fraud_response = await _predict_single(tx)
            results.append(fraud_response)
        except (ValueError, PydanticValidationError) as exc:
            # Per-row validation error — record error object, keep going.
            logger.warning("Batch row %d validation error: %s", idx, exc)
            results.append({"row": idx, "error": str(exc)})
        except asyncio.TimeoutError:
            logger.error("Batch row %d: SageMaker invocation timed out", idx)
            results.append({"row": idx, "error": "SageMaker invocation timed out"})
        except SageMakerUnavailableError as exc:
            logger.error("Batch row %d: SageMaker unavailable: %s", idx, exc)
            results.append({"row": idx, "error": str(exc)})

    return results


# ---------------------------------------------------------------------------
# POST /batch-predict
# ---------------------------------------------------------------------------


@router.post(
    "/batch-predict",
    response_model=None,
    tags=["Predict"],
    summary="Predict fraud risk for multiple transactions from a CSV file",
)
@limiter.limit("10/minute")
async def batch_predict(
    request: Request,
    file: UploadFile = File(...),
    _auth: None = Depends(verify_auth),
) -> JSONResponse:
    """Accept a CSV file and return a JSON array of FraudResponse or error objects.

    Requirements: 9.1, 9.2, 9.3, 9.4, 9.5, 9.6, 6.4, 8.2
    """
    try:
        results = await process_batch(file)
    except HTTPException as exc:
        return JSONResponse(
            status_code=exc.status_code,
            content=_error_response(exc.status_code, exc.detail),
        )

    # Serialise FraudResponse objects to dicts; error dicts pass through as-is.
    serialised: list[Any] = []
    for item in results:
        if isinstance(item, FraudResponse):
            serialised.append(item.model_dump())
        else:
            serialised.append(item)

    # ── Fire-and-forget S3 logging ─────────────────────────────────────────────
    if settings.S3_LOG_BUCKET and _HAS_S3_LOGGER:
        log_payload = {
            "method": request.method,
            "path": str(request.url.path),
            "client_ip": request.client.host if request.client else None,
            "filename": file.filename,
            "row_count": len(serialised),
        }
        asyncio.create_task(
            log_to_s3(settings.S3_LOG_BUCKET, "logs", log_payload)
        )

    return JSONResponse(status_code=200, content=serialised)
