"""
app/config.py — application configuration loaded from environment variables.

Uses pydantic-settings BaseSettings so every required field is validated at
import time.  If a required variable is absent, pydantic raises a
ValidationError which main.py catches and converts into a logged sys.exit(1).
"""

from __future__ import annotations

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    # ── Required variables ────────────────────────────────────────────────────
    AWS_REGION: str
    CLASSIFIER_ENDPOINT: str
    ANOMALY_ENDPOINT: str
    API_KEY: str

    # ── Optional variables with sensible defaults ─────────────────────────────
    ALLOWED_ORIGINS: str = "http://localhost:3000"
    ANOMALY_HIGH_THRESHOLD: float = 0.6

    # Optional — set to enable S3 request logging
    S3_LOG_BUCKET: str | None = None

    # Optional — set to enable JWT authentication
    JWT_SECRET: str | None = None
    JWT_ISSUER: str | None = None

    # Load from .env file when present; environment variables always take
    # precedence over file values.
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")
