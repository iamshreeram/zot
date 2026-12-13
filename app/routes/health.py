"""
health.py - Health and readiness endpoints for load balancers and orchestrators.
"""

from fastapi import APIRouter, Depends, Response, status
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession

from app.database import get_db

router = APIRouter(tags=["health"])


@router.get("/health")
@router.get("/health/")
async def health():
    """Basic liveness probe - app is running.

    Registered for both /health and /health/ so orchestrator probes (which do
    NOT follow redirects) get a 200 either way.
    """
    return {"status": "ok"}


@router.get("/health/ready")
async def readiness(response: Response, db: AsyncSession = Depends(get_db)):
    """Readiness probe - app is ready to serve traffic.

    Checks database connectivity.
    """
    try:
        await db.execute(text("SELECT 1"))
        return {"status": "ready", "database": "connected"}
    except Exception as e:
        response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE
        return {"status": "not_ready", "database": "disconnected", "error": str(e)}
