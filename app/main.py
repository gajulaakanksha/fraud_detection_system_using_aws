"""
app/main.py — FastAPI application entry point.

Startup validation: if any required environment variable is missing, an error
is logged naming the absent variable and the process exits with code 1.

Middleware wired here:
  - Request timing / logging middleware  (req 10.3)
  - CORSMiddleware                       (req 7.x)
  - SlowAPIMiddleware                    (req 8.x)

Global exception handlers:
  - RateLimitExceeded   → 429  (req 8.3)
  - RequestValidationError → 422  (req 10.1)
  - SageMakerUnavailableError → 502  (req 10.1)
  - asyncio.TimeoutError → 504  (req 10.1)
  - Exception (catch-all)  → 500  (req 10.2)
"""

from __future__ import annotations

import asyncio
import logging
import sys
import time
from datetime import datetime, timezone

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import ValidationError
from slowapi.errors import RateLimitExceeded
from slowapi.middleware import SlowAPIMiddleware

# ── Logging configuration ─────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
)
logger = logging.getLogger(__name__)

# ── Settings validation at startup ────────────────────────────────────────────
try:
    from app.config import Settings
    settings = Settings()
except ValidationError as exc:
    for error in exc.errors():
        field = ".".join(str(loc) for loc in error["loc"])
        logger.error(
            "Missing required environment variable: %s — %s",
            field,
            error["msg"],
        )
    sys.exit(1)
except Exception as exc:  # pragma: no cover
    logger.error("Failed to load configuration: %s", exc)
    sys.exit(1)

# ── Rate limiter (req 8.1, 8.2, 8.4) ─────────────────────────────────────────
from app.limiter import limiter  # noqa: E402

# ── FastAPI application ───────────────────────────────────────────────────────
app = FastAPI(
    title="Fraud Detection Backend",
    description=(
        "Real-time and batch fraud detection via two AWS SageMaker endpoints "
        "(XGBoost classifier + Random Forest anomaly detector)."
    ),
    version="0.1.0",
)

# Attach limiter to app state so SlowAPIMiddleware can find it
app.state.limiter = limiter

# ── CORS middleware (req 7.1, 7.2, 7.3, 7.4) ─────────────────────────────────
_raw_origins: str = settings.ALLOWED_ORIGINS.strip() if settings.ALLOWED_ORIGINS else ""
if _raw_origins:
    allowed_origins = [o.strip() for o in _raw_origins.split(",") if o.strip()]
else:
    allowed_origins = ["http://localhost:3000"]

if not allowed_origins:
    allowed_origins = ["http://localhost:3000"]

app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
    allow_credentials=True,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Content-Type", "X-API-Key", "Authorization"],
)

# ── SlowAPI middleware (req 8.4) ──────────────────────────────────────────────
app.add_middleware(SlowAPIMiddleware)


# ── Request timing / logging middleware (req 10.3) ───────────────────────────
@app.middleware("http")
async def log_requests(request: Request, call_next):
    """Log HTTP method, path, client IP, and duration in ms at INFO level."""
    start = time.monotonic()
    response = await call_next(request)
    duration_ms = (time.monotonic() - start) * 1000
    client_ip = request.client.host if request.client else "unknown"
    logger.info(
        "method=%s path=%s client_ip=%s duration_ms=%.2f status=%d",
        request.method,
        request.url.path,
        client_ip,
        duration_ms,
        response.status_code,
    )
    return response


# ── Helper: build structured error body ──────────────────────────────────────
def _error_body(status_code: int, message: str) -> dict:
    """Return the structured error dict required by Requirement 10.1."""
    return {
        "error": message,
        "status_code": status_code,
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }


# ── Rate-limit exceeded handler (req 8.3) ────────────────────────────────────
@app.exception_handler(RateLimitExceeded)
async def rate_limit_handler(request: Request, exc: RateLimitExceeded) -> JSONResponse:
    """Return HTTP 429 with a Retry-After header and ISO 8601 UTC timestamp."""
    retry_after: str = str(getattr(exc, "retry_after", 60))
    response = JSONResponse(
        status_code=429,
        content=_error_body(429, "Rate limit exceeded"),
    )
    response.headers["Retry-After"] = retry_after
    return response


# ── RequestValidationError handler (req 10.1) ────────────────────────────────
@app.exception_handler(RequestValidationError)
async def validation_error_handler(
    request: Request, exc: RequestValidationError
) -> JSONResponse:
    """Return HTTP 422 with structured error body for Pydantic validation failures."""
    logger.warning(
        "Validation error on %s %s: %s",
        request.method,
        request.url.path,
        exc.errors(),
    )
    return JSONResponse(
        status_code=422,
        content=_error_body(422, "Request validation error"),
    )


# ── SageMakerUnavailableError handler (req 10.1) ─────────────────────────────
# Import deferred to avoid circular import; placed after app creation.
from app.sagemaker_client import SageMakerUnavailableError  # noqa: E402


@app.exception_handler(SageMakerUnavailableError)
async def sagemaker_unavailable_handler(
    request: Request, exc: SageMakerUnavailableError
) -> JSONResponse:
    """Return HTTP 502 when a SageMaker endpoint is unavailable."""
    logger.error(
        "SageMaker unavailable on %s %s: %s",
        request.method,
        request.url.path,
        exc,
    )
    return JSONResponse(
        status_code=502,
        content=_error_body(502, str(exc) or "SageMaker endpoint unavailable"),
    )


# ── asyncio.TimeoutError handler (req 10.1) ──────────────────────────────────
@app.exception_handler(asyncio.TimeoutError)
async def timeout_handler(
    request: Request, exc: asyncio.TimeoutError
) -> JSONResponse:
    """Return HTTP 504 when a SageMaker invocation times out."""
    logger.error(
        "Timeout on %s %s",
        request.method,
        request.url.path,
    )
    return JSONResponse(
        status_code=504,
        content=_error_body(504, "SageMaker invocation timed out"),
    )


# ── Catch-all Exception handler (req 10.2) ───────────────────────────────────
@app.exception_handler(Exception)
async def unhandled_exception_handler(
    request: Request, exc: Exception
) -> JSONResponse:
    """Log full traceback at ERROR level; return HTTP 500 without exposing internals."""
    logger.exception(
        "Unhandled exception on %s %s",
        request.method,
        request.url.path,
    )
    return JSONResponse(
        status_code=500,
        content=_error_body(500, "Internal server error"),
    )


# ── Health router (req 5.1, 5.2, 5.3) ────────────────────────────────────────
from app.routes.health import router as health_router  # noqa: E402

app.include_router(health_router)

# ── /predict router ───────────────────────────────────────────────────────────
from app.routes.predict import router as predict_router  # noqa: E402

app.include_router(predict_router)

# ── /batch-predict router ─────────────────────────────────────────────────────
from app.routes.batch_predict import router as batch_predict_router  # noqa: E402

app.include_router(batch_predict_router)
