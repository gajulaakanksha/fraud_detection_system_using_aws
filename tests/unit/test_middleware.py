"""
tests/unit/test_middleware.py — unit tests for CORS middleware and rate limiter
wiring (task 8).

Uses FastAPI's TestClient (sync) so no event-loop setup is needed.
Environment variables required by Settings are patched via monkeypatch/os.environ
before the app module is imported inside each test.
"""

from __future__ import annotations

import importlib
import os
import sys
import types

import pytest
from fastapi.testclient import TestClient


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_REQUIRED_ENV = {
    "AWS_REGION": "us-east-1",
    "CLASSIFIER_ENDPOINT": "clf-endpoint",
    "ANOMALY_ENDPOINT": "ano-endpoint",
    "API_KEY": "test-api-key",
}


def _make_client(extra_env: dict[str, str] | None = None) -> TestClient:
    """Re-import app.main with a clean environment and return a TestClient."""
    env = {**_REQUIRED_ENV, **(extra_env or {})}
    # Remove any stale cached module so Settings re-reads our patched env.
    for mod_name in list(sys.modules.keys()):
        if mod_name.startswith("app"):
            del sys.modules[mod_name]

    old_env = os.environ.copy()
    try:
        os.environ.update(env)
        import app.main as main_mod  # noqa: PLC0415
        return TestClient(main_mod.app, raise_server_exceptions=False)
    finally:
        # Restore env (don't leave test pollution)
        os.environ.clear()
        os.environ.update(old_env)


# ---------------------------------------------------------------------------
# CORS middleware tests
# ---------------------------------------------------------------------------


class TestCORSMiddleware:
    """Verify CORSMiddleware is wired and responds correctly."""

    def test_cors_preflight_returns_200(self) -> None:
        client = _make_client()
        resp = client.options(
            "/health",
            headers={
                "Origin": "http://localhost:3000",
                "Access-Control-Request-Method": "GET",
            },
        )
        assert resp.status_code == 200

    def test_cors_origin_header_reflected(self) -> None:
        client = _make_client()
        resp = client.get("/health", headers={"Origin": "http://localhost:3000"})
        # FastAPI/Starlette echoes the allowed origin back.
        assert resp.headers.get("access-control-allow-origin") == "http://localhost:3000"

    def test_cors_default_origin_when_env_unset(self) -> None:
        """ALLOWED_ORIGINS defaults to http://localhost:3000 when not set."""
        # Don't pass ALLOWED_ORIGINS — relies on the Settings default.
        client = _make_client()
        resp = client.get("/health", headers={"Origin": "http://localhost:3000"})
        assert "access-control-allow-origin" in resp.headers

    def test_cors_custom_origin_via_env(self) -> None:
        """ALLOWED_ORIGINS env var is respected."""
        client = _make_client({"ALLOWED_ORIGINS": "https://example.com"})
        resp = client.get("/health", headers={"Origin": "https://example.com"})
        assert resp.headers.get("access-control-allow-origin") == "https://example.com"

    def test_cors_multiple_origins_parsed(self) -> None:
        """Comma-separated origins list is parsed and each origin is allowed."""
        client = _make_client(
            {"ALLOWED_ORIGINS": "https://a.com,https://b.com"}
        )
        for origin in ("https://a.com", "https://b.com"):
            resp = client.get("/health", headers={"Origin": origin})
            assert resp.headers.get("access-control-allow-origin") == origin, origin


# ---------------------------------------------------------------------------
# Rate limiter wiring tests
# ---------------------------------------------------------------------------


class TestRateLimiterWiring:
    """Smoke-test that rate-limiter decorators are in place on /predict routes."""

    def test_predict_stub_returns_401_or_422(self) -> None:
        """POST /predict without credentials returns 401 (auth) or 422 (validation)."""
        client = _make_client()
        resp = client.post("/predict")
        # Real implementation: missing API key → 401; missing body → 422
        assert resp.status_code in (401, 422)

    def test_batch_predict_requires_auth(self) -> None:
        """POST /batch-predict without credentials returns 401 (auth required)."""
        client = _make_client()
        resp = client.post("/batch-predict")
        assert resp.status_code == 401

    def test_limiter_attached_to_app_state(self) -> None:
        """app.state.limiter must be set so SlowAPIMiddleware can find it."""
        for mod_name in list(sys.modules.keys()):
            if mod_name.startswith("app"):
                del sys.modules[mod_name]

        old_env = os.environ.copy()
        try:
            os.environ.update(_REQUIRED_ENV)
            import app.main as main_mod  # noqa: PLC0415
            assert hasattr(main_mod.app.state, "limiter")
        finally:
            os.environ.clear()
            os.environ.update(old_env)


# ---------------------------------------------------------------------------
# Rate-limit exceeded handler test
# ---------------------------------------------------------------------------


class TestRateLimitExceededHandler:
    """Verify the 429 handler returns the correct shape and Retry-After header."""

    def test_handler_returns_429_with_retry_after(self) -> None:
        """Directly invoke the handler to check response shape."""
        for mod_name in list(sys.modules.keys()):
            if mod_name.startswith("app"):
                del sys.modules[mod_name]

        old_env = os.environ.copy()
        try:
            os.environ.update(_REQUIRED_ENV)
            import app.main as main_mod  # noqa: PLC0415
            from slowapi.errors import RateLimitExceeded  # noqa: PLC0415

            # Build a minimal mock request
            from starlette.requests import Request  # noqa: PLC0415

            scope = {
                "type": "http",
                "method": "POST",
                "path": "/predict",
                "query_string": b"",
                "headers": [],
            }
            request = Request(scope)

            # RateLimitExceeded expects a limit object with an error_message
            # attribute; use a simple namespace to satisfy the interface.
            limit_obj = types.SimpleNamespace(error_message=None)
            exc = RateLimitExceeded.__new__(RateLimitExceeded)
            Exception.__init__(exc, "100 per 1 minute")
            exc.limit = limit_obj

            import asyncio  # noqa: PLC0415
            import json  # noqa: PLC0415

            response = asyncio.get_event_loop().run_until_complete(
                main_mod.rate_limit_handler(request, exc)
            )
            assert response.status_code == 429
            assert "retry-after" in response.headers
            data = json.loads(response.body)
            assert data["error"] == "Rate limit exceeded"
            assert data["status_code"] == 429
            assert "timestamp" in data
        finally:
            os.environ.clear()
            os.environ.update(old_env)
