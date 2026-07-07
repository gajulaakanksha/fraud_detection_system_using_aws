"""
app/routes/health.py — Health check endpoint.

Exposes GET /health with no authentication required.

Requirements: 5.1, 5.2, 5.3
"""

from __future__ import annotations

from fastapi import APIRouter

router = APIRouter()


@router.get(
    "/health",
    tags=["Health"],
    summary="Liveness probe",
    response_model=dict,
)
async def health() -> dict:
    """Return service status.

    No authentication required.  Load balancers and monitoring tools call
    this endpoint to verify the service is alive (Requirement 5.1, 5.2).
    """
    return {"status": "ok", "service": "fraud-detection-backend"}
