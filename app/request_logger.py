"""
app/request_logger.py — Optional S3 request logger.

Persists request/response payloads as JSON objects to an S3 bucket under the
prefix ``logs/{YYYY-MM-DD}/{uuid4}.json``.

Usage (fire-and-forget — never blocks the primary response):

    if settings.S3_LOG_BUCKET:
        asyncio.create_task(
            log_to_s3(settings.S3_LOG_BUCKET, "logs", payload)
        )

Any S3 errors are caught and written to the local log so they never surface
to callers (Requirement 10.5).
"""

from __future__ import annotations

import asyncio
import json
import logging
import uuid
from datetime import datetime, timezone

import boto3

logger = logging.getLogger(__name__)

# Module-level S3 client.  boto3 reads credentials from the environment /
# IAM instance role at runtime; no credentials are hard-coded here.
s3_client = boto3.client("s3")


async def log_to_s3(bucket: str, prefix: str, payload: dict) -> None:
    """Asynchronously write *payload* as a JSON object to S3.

    The object key follows the pattern::

        {prefix}/{YYYY-MM-DD}/{uuid4}.json

    All exceptions are caught and logged locally so that a logging failure
    never affects the primary API response.

    Args:
        bucket:  S3 bucket name (value of ``S3_LOG_BUCKET``).
        prefix:  Key prefix — typically ``"logs"``.
        payload: Dict to serialise as JSON; must be JSON-serialisable.

    Requirement: 10.5
    """
    try:
        date_str = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        key = f"{prefix}/{date_str}/{uuid.uuid4()}.json"

        await asyncio.to_thread(
            s3_client.put_object,
            Bucket=bucket,
            Key=key,
            Body=json.dumps(payload),
            ContentType="application/json",
        )

        logger.debug("S3 log written: s3://%s/%s", bucket, key)

    except Exception as exc:  # noqa: BLE001
        # Log the error locally but do NOT re-raise — this keeps the
        # fire-and-forget contract intact (Requirement 10.5 / design §5).
        logger.error(
            "Failed to write request log to S3 (bucket=%s): %s",
            bucket,
            exc,
        )
