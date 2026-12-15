import logging
from pathlib import Path

import redis
from django.conf import settings
from django.db import IntegrityError, connection, transaction
from django.utils import timezone
from rest_framework import status
from rest_framework.parsers import FormParser, MultiPartParser
from rest_framework.response import Response
from rest_framework.views import APIView

from apps.gallery.models import Photo
from apps.gallery.serializers import CheckHashesSerializer
from apps.gallery.services.storage import StorageService, UnsupportedMediaError
from apps.gallery.tasks import process_uploaded_photo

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


class CheckHashesView(APIView):
    """Check which SHA-256 hashes already exist in the gallery to skip duplicates."""

    def post(self, request):
        serializer = CheckHashesSerializer(data=request.data)
        serializer.is_valid(raise_exception=True)
        hashes = serializer.validated_data["hashes"]

        if not hashes:
            return Response(
                {"existing_hashes": [], "missing_hashes": []},
                status=status.HTTP_200_OK,
            )

        existing = set(
            Photo.objects.filter(sha256__in=hashes).values_list("sha256", flat=True)
        )
        existing_hashes = [h for h in hashes if h in existing]
        missing_hashes = [h for h in hashes if h not in existing]

        return Response(
            {
                "existing_hashes": existing_hashes,
                "missing_hashes": missing_hashes,
            },
            status=status.HTTP_200_OK,
        )


class PhotoUploadView(APIView):
    """
    Accept single or multiple uploaded photos, deduplicate by SHA-256,
    persist originals to disk, and enqueue Celery media processing.
    """

    parser_classes = (MultiPartParser, FormParser)

    def post(self, request):
        uploaded_files = request.FILES.getlist("files")
        if not uploaded_files and "file" in request.FILES:
            uploaded_files = [request.FILES["file"]]

        if not uploaded_files:
            return Response(
                {"detail": "No files were provided under 'files'."},
                status=status.HTTP_400_BAD_REQUEST,
            )

        relative_paths = request.data.getlist("relative_paths")
        storage = StorageService()

        accepted = []
        skipped = []
        errors = []

        for index, uploaded_file in enumerate(uploaded_files):
            rel_source = (
                relative_paths[index]
                if index < len(relative_paths)
                else uploaded_file.name
            )
            original_name = Path(uploaded_file.name).name

            try:
                sha256, file_size, tmp_path, ext = storage.stage_upload_and_hash(
                    uploaded_file
                )
            except UnsupportedMediaError as exc:
                errors.append(
                    {
                        "filename": original_name,
                        "relative_source_path": rel_source,
                        "error": str(exc),
                    }
                )
                continue
            except Exception as exc:
                logger.exception("Failed staging uploaded file %s", original_name)
                errors.append(
                    {
                        "filename": original_name,
                        "relative_source_path": rel_source,
                        "error": f"Upload failed: {exc}",
                    }
                )
                continue

            existing = Photo.objects.filter(sha256=sha256).first()
            if existing is not None:
                storage.discard_staged_file(tmp_path)
                skipped.append(
                    {
                        "id": str(existing.id),
                        "filename": original_name,
                        "relative_source_path": rel_source,
                        "sha256": sha256,
                        "reason": "duplicate",
                    }
                )
                continue

            try:
                with transaction.atomic():
                    permanent_rel_path = storage.commit_staged_original(
                        tmp_path, sha256, ext
                    )
                    photo = Photo.objects.create(
                        original_filename=original_name,
                        relative_source_path=rel_source,
                        file_path=permanent_rel_path,
                        sha256=sha256,
                        file_size=file_size,
                        media_status=Photo.MediaStatus.PENDING,
                        ai_status=Photo.AIStatus.PENDING,
                    )
                    photo_id = str(photo.id)
                    transaction.on_commit(
                        lambda pid=photo_id: process_uploaded_photo.delay(pid)
                    )
                accepted.append(
                    {
                        "id": photo_id,
                        "filename": original_name,
                        "relative_source_path": rel_source,
                        "sha256": sha256,
                        "file_size": file_size,
                        "status": Photo.MediaStatus.PENDING,
                    }
                )
            except IntegrityError:
                storage.discard_staged_file(tmp_path)
                existing = Photo.objects.filter(sha256=sha256).first()
                skipped.append(
                    {
                        "id": str(existing.id) if existing else None,
                        "filename": original_name,
                        "relative_source_path": rel_source,
                        "sha256": sha256,
                        "reason": "duplicate",
                    }
                )
            except Exception as exc:
                storage.discard_staged_file(tmp_path)
                logger.exception("Failed persisting photo %s", original_name)
                errors.append(
                    {
                        "filename": original_name,
                        "relative_source_path": rel_source,
                        "error": str(exc),
                    }
                )

        response_status = (
            status.HTTP_202_ACCEPTED
            if accepted or skipped
            else status.HTTP_400_BAD_REQUEST
        )
        return Response(
            {
                "accepted": accepted,
                "skipped": skipped,
                "errors": errors,
            },
            status=response_status,
        )
