"""
tests/conftest.py — shared pytest fixtures.

Provides:
  - ``async_client``:                   httpx AsyncClient wrapping the FastAPI app
  - ``mock_sagemaker_success``:         both endpoints return valid results
  - ``mock_sagemaker_classifier_fail``: classifier raises SageMakerUnavailableError
  - ``mock_sagemaker_anomaly_fail``:    anomaly detector raises SageMakerUnavailableError
  - ``mock_sagemaker_timeout``:         both endpoints raise asyncio.TimeoutError

All SageMaker and S3 calls are patched so no live AWS credentials are required
(Requirement 14.6).
"""

from __future__ import annotations

import asyncio
import os
from typing import AsyncGenerator
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
import pytest_asyncio
from httpx import ASGITransport, AsyncClient

# ── Environment setup ─────────────────────────────────────────────────────────
# Set required environment variables BEFORE importing the FastAPI app so that
# pydantic-settings validation succeeds without a real .env file.
os.environ.setdefault("AWS_REGION", "us-east-1")
os.environ.setdefault("CLASSIFIER_ENDPOINT", "test-classifier-endpoint")
os.environ.setdefault("ANOMALY_ENDPOINT", "test-anomaly-endpoint")
os.environ.setdefault("API_KEY", "test-api-key-12345")
os.environ.setdefault("ALLOWED_ORIGINS", "http://localhost:3000")

# Import app AFTER env vars are set
from app.main import app  # noqa: E402
from app.sagemaker_client import SageMakerUnavailableError  # noqa: E402

# ---------------------------------------------------------------------------
# Constants reused across fixtures
# ---------------------------------------------------------------------------

# A valid API key matching the env var set above
VALID_API_KEY = "test-api-key-12345"

# Pre-built mock SageMaker return values
_CLASSIFIER_SUCCESS = {"probability": 0.85, "label": 1}
_ANOMALY_SUCCESS = {"score": 0.72}

_CLASSIFIER_SUCCESS_LOW = {"probability": 0.15, "label": 0}
_ANOMALY_SUCCESS_LOW = {"score": 0.10}

# ---------------------------------------------------------------------------
# Async client fixture
# ---------------------------------------------------------------------------


@pytest_asyncio.fixture
async def async_client() -> AsyncGenerator[AsyncClient, None]:
    """Yield an httpx AsyncClient that drives the FastAPI app in-process.

    The client automatically includes the valid API key header so most tests
    do not need to set it explicitly.  Tests that specifically test auth
    behaviour should override the header.

    No real network or AWS calls occur — this fixture pairs with the mock
    SageMaker fixtures below.

    Requirement: 14.6
    """
    async with AsyncClient(
        transport=ASGITransport(app=app),
        base_url="http://testserver",
        headers={"X-API-Key": VALID_API_KEY},
    ) as client:
        yield client


# ---------------------------------------------------------------------------
# SageMaker mock fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def mock_sagemaker_success():
    """Patch SageMakerClient.invoke so both endpoints return valid results.

    Classifier returns  ``{"probability": 0.85, "label": 1}``
    Anomaly returns     ``{"score": 0.72}``

    The mock inspects ``response_type`` to return the appropriate dict,
    matching the interface of the real ``SageMakerClient.invoke``.
    """

    async def _fake_invoke(endpoint_name: str, csv_payload: str, response_type: str) -> dict:
        if response_type == "classifier":
            return dict(_CLASSIFIER_SUCCESS)
        return dict(_ANOMALY_SUCCESS)

    with patch(
        "app.sagemaker_client.SageMakerClient.invoke",
        side_effect=_fake_invoke,
    ) as mock_invoke:
        # Also patch boto3.client so no real AWS session is created
        with patch("boto3.client", return_value=MagicMock()):
            yield mock_invoke


@pytest.fixture
def mock_sagemaker_success_low_risk():
    """Patch SageMakerClient.invoke to return a low-risk (APPROVE) result.

    Classifier returns  ``{"probability": 0.15, "label": 0}``
    Anomaly returns     ``{"score": 0.10}``
    """

    async def _fake_invoke(endpoint_name: str, csv_payload: str, response_type: str) -> dict:
        if response_type == "classifier":
            return dict(_CLASSIFIER_SUCCESS_LOW)
        return dict(_ANOMALY_SUCCESS_LOW)

    with patch(
        "app.sagemaker_client.SageMakerClient.invoke",
        side_effect=_fake_invoke,
    ) as mock_invoke:
        with patch("boto3.client", return_value=MagicMock()):
            yield mock_invoke


@pytest.fixture
def mock_sagemaker_classifier_fail():
    """Patch SageMakerClient.invoke so the classifier raises SageMakerUnavailableError.

    The anomaly detector is never called because asyncio.gather propagates the
    first exception.  Tests using this fixture should expect HTTP 502.

    Requirement: 3.4
    """

    async def _fake_invoke(endpoint_name: str, csv_payload: str, response_type: str) -> dict:
        if response_type == "classifier":
            raise SageMakerUnavailableError(
                f"SageMaker endpoint '{endpoint_name}' returned HTTP 503"
            )
        return dict(_ANOMALY_SUCCESS)

    with patch(
        "app.sagemaker_client.SageMakerClient.invoke",
        side_effect=_fake_invoke,
    ) as mock_invoke:
        with patch("boto3.client", return_value=MagicMock()):
            yield mock_invoke


@pytest.fixture
def mock_sagemaker_anomaly_fail():
    """Patch SageMakerClient.invoke so the anomaly detector raises SageMakerUnavailableError.

    Tests using this fixture should expect HTTP 502.

    Requirement: 3.5
    """

    async def _fake_invoke(endpoint_name: str, csv_payload: str, response_type: str) -> dict:
        if response_type == "anomaly":
            raise SageMakerUnavailableError(
                f"SageMaker endpoint '{endpoint_name}' returned HTTP 503"
            )
        return dict(_CLASSIFIER_SUCCESS)

    with patch(
        "app.sagemaker_client.SageMakerClient.invoke",
        side_effect=_fake_invoke,
    ) as mock_invoke:
        with patch("boto3.client", return_value=MagicMock()):
            yield mock_invoke


@pytest.fixture
def mock_sagemaker_timeout():
    """Patch SageMakerClient.invoke so every call raises asyncio.TimeoutError.

    Tests using this fixture should expect HTTP 504.

    Requirement: 3.6
    """

    async def _fake_invoke(endpoint_name: str, csv_payload: str, response_type: str) -> dict:
        raise asyncio.TimeoutError()

    with patch(
        "app.sagemaker_client.SageMakerClient.invoke",
        side_effect=_fake_invoke,
    ) as mock_invoke:
        with patch("boto3.client", return_value=MagicMock()):
            yield mock_invoke


# ---------------------------------------------------------------------------
# Convenience: sample transaction payload
# ---------------------------------------------------------------------------


@pytest.fixture
def sample_transaction_payload() -> dict:
    """Return a valid TransactionInput JSON-serialisable dict for use in tests."""
    return {
        "step": 1,
        "type": "TRANSFER",
        "amount": 9000.0,
        "oldbalanceOrg": 10000.0,
        "newbalanceOrig": 1000.0,
        "oldbalanceDest": 0.0,
        "newbalanceDest": 9000.0,
    }
