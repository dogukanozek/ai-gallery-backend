import logging

import redis
from django.conf import settings
from django.db import connection
from django.utils import timezone
from rest_framework import status
from rest_framework.response import Response
from rest_framework.views import APIView

logger = logging.getLogger(__name__)


def _check_database() -> dict[str, str]:
    """Verify PostgreSQL connectivity and pgvector availability."""
    try:
        with connection.cursor() as cursor:
            cursor.execute("SELECT 1;")
            cursor.execute(
                "SELECT extversion FROM pg_extension WHERE extname = 'vector';"
            )
            enabled_row = cursor.fetchone()
            if enabled_row:
                return {"database": "ok", "pgvector": f"enabled:{enabled_row[0]}"}

            cursor.execute(
                "SELECT default_version FROM pg_available_extensions WHERE name = 'vector';"
            )
            available_row = cursor.fetchone()
            if available_row:
                return {"database": "ok", "pgvector": f"available:{available_row[0]}"}

            return {"database": "ok", "pgvector": "missing"}
    except Exception as exc:
        logger.warning("Database health check failed: %s", exc)
        return {"database": "error", "pgvector": "unknown"}


def _check_redis() -> str:
    """Verify Redis broker connectivity."""
    try:
        client = redis.from_url(settings.CELERY_BROKER_URL, socket_connect_timeout=2)
        if client.ping():
            return "ok"
        return "error"
    except Exception as exc:
        logger.warning("Redis health check failed: %s", exc)
        return "error"


class HealthCheckView(APIView):
    """System health and connectivity endpoint for frontend and container probes."""

    def get(self, request):
        db_status = _check_database()
        redis_status = _check_redis()

        is_healthy = (
            db_status["database"] == "ok"
            and db_status["pgvector"] != "missing"
            and redis_status == "ok"
        )
        payload = {
            "status": "ok" if is_healthy else "degraded",
            "mode": "single_user_local",
            "timestamp": timezone.now().isoformat(),
            "services": {
                "database": db_status["database"],
                "pgvector": db_status["pgvector"],
                "redis": redis_status,
            },
        }
        http_status = (
            status.HTTP_200_OK
            if is_healthy
            else status.HTTP_503_SERVICE_UNAVAILABLE
        )
        return Response(payload, status=http_status)
