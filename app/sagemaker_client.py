"""
app/sagemaker_client.py — async wrapper around the boto3 SageMaker Runtime client.

Responsibilities:
  - Wrap synchronous boto3 ``invoke_endpoint`` calls with ``asyncio.to_thread``
    so they do not block the event loop (Requirement 3.2).
  - Apply a 10-second timeout via ``asyncio.wait_for`` so callers receive an
    ``asyncio.TimeoutError`` when SageMaker is slow (Requirement 3.6).
  - Raise ``SageMakerUnavailableError`` for any non-200 HTTP response from
    SageMaker (Requirements 3.4, 3.5).
  - Parse the response body JSON and return a typed dict for the downstream
    ``ResponseAggregator`` (Requirements 3.3, 4.1).
"""

from __future__ import annotations

import asyncio
import json
import logging

import boto3

logger = logging.getLogger(__name__)

# Timeout applied to every SageMaker invocation (seconds).
_INVOKE_TIMEOUT: float = 10.0


class SageMakerUnavailableError(Exception):
    """Raised when a SageMaker endpoint returns a non-200 HTTP status code.

    Requirements: 3.4, 3.5
    """


class SageMakerClient:
    """Async-friendly wrapper around boto3's ``sagemaker-runtime`` client.

    Parameters
    ----------
    region:
        AWS region name (e.g. ``"us-east-1"``).  Passed directly to
        ``boto3.client`` as ``region_name``.
    """

    def __init__(self, region: str) -> None:
        self._client = boto3.client("sagemaker-runtime", region_name=region)

    async def invoke(
        self,
        endpoint_name: str,
        csv_payload: str,
        response_type: str,
    ) -> dict:
        """Invoke a SageMaker endpoint asynchronously and return parsed output.

        Parameters
        ----------
        endpoint_name:
            The name of the SageMaker endpoint to call.
        csv_payload:
            A single-line CSV string produced by ``PayloadBuilder``.
        response_type:
            Either ``"classifier"`` or ``"anomaly"``.  Controls how the
            response body is parsed.

        Returns
        -------
        dict
            - ``response_type="classifier"``: ``{"probability": float, "label": int}``
            - ``response_type="anomaly"``:    ``{"score": float}``

        Raises
        ------
        SageMakerUnavailableError
            If the endpoint returns a non-200 HTTP status code.
        asyncio.TimeoutError
            If the invocation does not complete within 10 seconds.
        """
        try:
            response = await asyncio.wait_for(
                asyncio.to_thread(
                    self._client.invoke_endpoint,
                    EndpointName=endpoint_name,
                    ContentType="text/csv",
                    Body=csv_payload,
                ),
                timeout=_INVOKE_TIMEOUT,
            )
        except asyncio.TimeoutError:
            logger.error(
                "SageMaker invocation timed out after %.1f s "
                "(endpoint=%s, response_type=%s)",
                _INVOKE_TIMEOUT,
                endpoint_name,
                response_type,
            )
            raise

        # ── Check HTTP status ────────────────────────────────────────────────
        status_code: int = response["ResponseMetadata"]["HTTPStatusCode"]
        if status_code != 200:
            logger.error(
                "SageMaker endpoint returned non-200 status %d "
                "(endpoint=%s, response_type=%s)",
                status_code,
                endpoint_name,
                response_type,
            )
            raise SageMakerUnavailableError(
                f"SageMaker endpoint '{endpoint_name}' returned HTTP {status_code}"
            )

        # ── Parse response body ──────────────────────────────────────────────
        body_bytes: bytes = response["Body"].read()
        body: dict = json.loads(body_bytes)

        if response_type == "classifier":
            return {
                "probability": float(body["probability"]),
                "label": int(body["label"]),
            }

        # response_type == "anomaly"
        return {
            "score": float(body["score"]),
        }
