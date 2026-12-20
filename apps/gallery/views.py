import io
import json
import logging
import math
import mimetypes
import re
import uuid
from datetime import datetime, time as dt_time, timezone as dt_timezone
from pathlib import Path

import redis
from django.conf import settings
from django.db import IntegrityError, connection, transaction
from django.db.models import (
    Case,
    CharField,
    Count,
    F,
    FloatField,
    Func,
    IntegerField,
    OuterRef,
    Q,
    Subquery,
    TextField,
    Value,
    When,
)
from django.db.models.fields.json import KeyTextTransform
from django.db.models.functions import Coalesce, ExtractYear, NullIf
from django.http import FileResponse, Http404, HttpResponse
from django.shortcuts import get_object_or_404
from django.utils import timezone
from django.utils.dateparse import parse_date, parse_datetime
from PIL import Image, ImageOps
from pgvector.django import CosineDistance
from rest_framework import generics, status
from rest_framework.parsers import FormParser, MultiPartParser
from rest_framework.response import Response
from rest_framework.views import APIView

from apps.ai_pipeline.clustering import merge_person_clusters, recluster_all_faces
from apps.ai_pipeline.models import Face, PersonCluster
from apps.ai_pipeline.registry import get_semantic_embedder
from apps.ai_pipeline.tasks import run_faces_for_photo, run_ocr_for_photo
from apps.gallery.models import Album, Photo
from apps.gallery.pagination import (
    AlbumCursorPagination,
    PersonCursorPagination,
    PhotoCursorPagination,
)
from apps.gallery.serializers import (
    AlbumCreateSerializer,
    AlbumPhotosActionSerializer,
    AlbumSerializer,
    BulkFavoriteSerializer,
    BulkPhotoIdsSerializer,
    CheckHashesSerializer,
    PersonClusterBulkDeleteSerializer,
    PersonClusterMergeSerializer,
    PersonClusterReclusterSerializer,
    PersonClusterSerializer,
    PhotoReprocessSerializer,
    PhotoSerializer,
    PhotoUpdateSerializer,
)
from apps.gallery.services.library_scanner import (
    discover_photo_roots,
    get_scan_state,
)
from apps.gallery.services.storage import (
    StorageService,
    UnsupportedMediaError,
    sanitize_filename,
    sanitize_relative_path,
)
from apps.gallery.tasks import process_uploaded_photo, scan_local_library_task
from config.redis_client import get_redis_client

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
        client = get_redis_client()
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
            raw_rel_source = (
                relative_paths[index]
                if index < len(relative_paths)
                else uploaded_file.name
            )
            original_name = sanitize_filename(uploaded_file.name)
            rel_source = sanitize_relative_path(raw_rel_source) or original_name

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

            committed_path = None
            try:
                permanent_rel_path = storage.get_original_relative_path(sha256, ext)
                with transaction.atomic():
                    photo = Photo.objects.create(
                        original_filename=original_name,
                        relative_source_path=rel_source,
                        file_path=permanent_rel_path,
                        sha256=sha256,
                        file_size=file_size,
                        media_status=Photo.MediaStatus.PENDING,
                        ai_status=Photo.AIStatus.PENDING,
                    )
                    committed_path = storage.commit_staged_original(
                        tmp_path, sha256, ext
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
                if committed_path and storage.is_managed_path(committed_path):
                    storage.resolve_path(committed_path).unlink(missing_ok=True)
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


def _parse_filter_datetime(raw_value: str | None, *, end_of_day: bool = False):
    """Parse an ISO date or datetime query parameter into a timezone-aware datetime."""
    cleaned = (raw_value or "").strip()
    if not cleaned:
        return None
    d = parse_date(cleaned)
    if d is not None:
        return datetime.combine(
            d,
            dt_time.max if end_of_day else dt_time.min,
            tzinfo=dt_timezone.utc,
        )
    dt = parse_datetime(cleaned)
    if dt is not None:
        if timezone.is_naive(dt):
            return timezone.make_aware(dt, dt_timezone.utc)
        return dt
    return None


def _parse_non_negative_int(raw_value: str | None) -> int | None:
    cleaned = (raw_value or "").strip()
    if not cleaned:
        return None
    try:
        val = int(cleaned)
        return val if val >= 0 else None
    except ValueError:
        return None


def _parse_min_similarity(raw_value: str | None, default: float) -> float:
    if raw_value is None or raw_value == "":
        return default
    try:
        val = float(raw_value)
    except (TypeError, ValueError):
        return default
    if not math.isfinite(val):
        return default
    return max(0.0, min(1.0, val))


def _build_caption_search_q(query: str) -> Q | None:
    """Delegate TR->EN expanded word-boundary caption search to ai_pipeline.search."""
    from apps.ai_pipeline.search import build_caption_regex_q

    return build_caption_regex_q(query, field_prefix="ai_caption")


class PhotoListView(generics.ListAPIView):
    """
    Unified cursor-paginated gallery endpoint combining semantic vector search,
    face/person filters, OCR text filters, favorites, albums, and date sorting
    in a single PostgreSQL query.
    """

    serializer_class = PhotoSerializer
    pagination_class = PhotoCursorPagination

    def get_queryset(self):
        self._has_semantic_vector = False
        qs = Photo.objects.annotate(
            effective_date=Coalesce("taken_at", "created_at"),
            has_semantic_ann=Case(
                When(semantic_embedding__isnull=False, then=Value(1)),
                default=Value(0),
                output_field=IntegerField(),
            ),
        ).defer("semantic_embedding")

        semantic_query = (
            self.request.query_params.get("semantic_query")
            or self.request.query_params.get("q")
            or ""
        ).strip()[:256]
        if semantic_query:
            embed_result = get_semantic_embedder().embed_text(semantic_query)
            if not embed_result.vector:
                return qs.none()
            default_min_sim = float(
                getattr(settings, "SEMANTIC_MIN_SIMILARITY", 0.09)
            )
            min_similarity = _parse_min_similarity(
                self.request.query_params.get("min_similarity"),
                default=default_min_sim,
            )
            max_distance = max(0.0, 1.0 - min_similarity)
            self._has_semantic_vector = True
            caption_q = _build_caption_search_q(semantic_query)
            base_distance = CosineDistance("semantic_embedding", embed_result.vector)
            if caption_q is not None:
                qs = (
                    qs.filter(semantic_embedding__isnull=False)
                    .annotate(
                        semantic_distance=Case(
                            When(caption_q, then=base_distance - Value(0.2)),
                            default=base_distance,
                            output_field=FloatField(),
                        )
                    )
                    .filter(Q(semantic_distance__lte=max_distance) | caption_q)
                )
            else:
                qs = (
                    qs.filter(semantic_embedding__isnull=False)
                    .annotate(semantic_distance=base_distance)
                    .filter(semantic_distance__lte=max_distance)
                )

        favorite_param = self.request.query_params.get("favorite")
        if favorite_param in ("true", "1", "yes"):
            qs = qs.filter(is_favorite=True)
        elif favorite_param in ("false", "0", "no"):
            qs = qs.filter(is_favorite=False)

        search_param = (self.request.query_params.get("search") or "").strip()
        if search_param:
            qs = qs.filter(
                Q(original_filename__icontains=search_param)
                | Q(relative_source_path__icontains=search_param)
                | Q(ocr_text__icontains=search_param)
                | Q(ai_caption__icontains=search_param)
            )

        has_text_param = self.request.query_params.get("has_text")
        if has_text_param in ("true", "1", "yes"):
            qs = qs.filter(has_text=True)
        elif has_text_param in ("false", "0", "no"):
            qs = qs.filter(has_text=False)

        has_faces_param = self.request.query_params.get("has_faces")
        if has_faces_param in ("true", "1", "yes"):
            qs = qs.filter(faces__isnull=False).distinct()
        elif has_faces_param in ("false", "0", "no"):
            qs = qs.filter(faces__isnull=True)

        ocr_query = (self.request.query_params.get("ocr_query") or "").strip()
        if ocr_query:
            qs = qs.filter(ocr_text__icontains=ocr_query)

        album_id = (self.request.query_params.get("album") or "").strip()
        if album_id:
            try:
                uuid.UUID(album_id)
            except ValueError:
                return qs.none()
            qs = qs.filter(albums__id=album_id)

        ai_status_param = (self.request.query_params.get("ai_status") or "").strip().upper()
        if ai_status_param in Photo.AIStatus.values:
            qs = qs.filter(ai_status=ai_status_param)

        persons_param = (self.request.query_params.get("persons") or "").strip()
        if persons_param:
            person_ids = []
            for raw_id in persons_param.split(","):
                cleaned = raw_id.strip()
                if not cleaned:
                    continue
                try:
                    person_ids.append(uuid.UUID(cleaned))
                except ValueError:
                    return qs.none()
            if person_ids:
                qs = qs.filter(faces__cluster_id__in=person_ids).annotate(
                    matched_person_count=Count(
                        "faces__cluster_id",
                        filter=Q(faces__cluster_id__in=person_ids),
                        distinct=True,
                    )
                ).filter(matched_person_count=len(set(person_ids)))

        date_from = _parse_filter_datetime(
            self.request.query_params.get("date_from"), end_of_day=False
        )
        if date_from is not None:
            qs = qs.filter(effective_date__gte=date_from)

        date_to = _parse_filter_datetime(
            self.request.query_params.get("date_to"), end_of_day=True
        )
        if date_to is not None:
            qs = qs.filter(effective_date__lte=date_to)

        exact_faces = _parse_non_negative_int(
            self.request.query_params.get("face_count")
        )
        min_faces = _parse_non_negative_int(
            self.request.query_params.get("min_faces")
        )
        max_faces = _parse_non_negative_int(
            self.request.query_params.get("max_faces")
        )
        if (
            exact_faces is not None
            or min_faces is not None
            or max_faces is not None
        ):
            face_count_subquery = Coalesce(
                Subquery(
                    Face.objects.filter(photo_id=OuterRef("pk"))
                    .order_by()
                    .values("photo_id")
                    .annotate(c=Count("id"))
                    .values("c")[:1],
                    output_field=IntegerField(),
                ),
                0,
            )
            qs = qs.annotate(detected_face_count=face_count_subquery)
            if exact_faces is not None:
                qs = qs.filter(detected_face_count=exact_faces)
            if min_faces is not None:
                qs = qs.filter(detected_face_count__gte=min_faces)
            if max_faces is not None:
                qs = qs.filter(detected_face_count__lte=max_faces)

        orientation = (
            self.request.query_params.get("orientation") or ""
        ).strip().lower()
        if orientation == "landscape":
            qs = qs.filter(width__isnull=False, height__isnull=False, width__gt=F("height"))
        elif orientation == "portrait":
            qs = qs.filter(width__isnull=False, height__isnull=False, height__gt=F("width"))
        elif orientation == "square":
            qs = qs.filter(width__isnull=False, height__isnull=False, width=F("height"))

        folder = (self.request.query_params.get("folder") or "").strip().strip("/")
        if folder:
            qs = qs.filter(
                Q(relative_source_path__istartswith=f"{folder}/")
                | Q(relative_source_path__iexact=folder)
            )

        camera = (self.request.query_params.get("camera") or "").strip()
        if camera:
            qs = qs.filter(
                Q(exif_data__Make__icontains=camera)
                | Q(exif_data__Model__icontains=camera)
            )

        return qs


class PhotoDetailView(APIView):
    """Retrieve, update favorite status, or delete a single photo."""

    def get(self, request, photo_id):
        photo = get_object_or_404(Photo, id=photo_id)
        return Response(PhotoSerializer(photo).data, status=status.HTTP_200_OK)

    def patch(self, request, photo_id):
        photo = get_object_or_404(Photo, id=photo_id)
        serializer = PhotoUpdateSerializer(photo, data=request.data, partial=True)
        serializer.is_valid(raise_exception=True)
        serializer.save()
        return Response(PhotoSerializer(photo).data, status=status.HTTP_200_OK)

    def delete(self, request, photo_id):
        photo = get_object_or_404(
            Photo.objects.only("id", "source_type", "file_path", "thumb_300_path", "thumb_1080_path"),
            id=photo_id,
        )
        storage = StorageService()
        snapshot = (photo.source_type, photo.file_path, photo.thumb_300_path, photo.thumb_1080_path)
        with transaction.atomic():
            photo.delete()
            transaction.on_commit(
                lambda s=snapshot: storage.delete_photo_files(
                    type(
                        "_DeletedPhoto",
                        (),
                        {
                            "source_type": s[0],
                            "file_path": s[1],
                            "thumb_300_path": s[2],
                            "thumb_1080_path": s[3],
                        },
                    )()
                )
            )
        return Response(status=status.HTTP_204_NO_CONTENT)


class PhotoBulkFavoriteView(APIView):
    """Set or clear favorite status for multiple photos in a single request."""

    def post(self, request):
        serializer = BulkFavoriteSerializer(data=request.data)
        serializer.is_valid(raise_exception=True)
        photo_ids = serializer.validated_data["photo_ids"]
        is_favorite = serializer.validated_data["is_favorite"]

        updated = Photo.objects.filter(id__in=photo_ids).update(is_favorite=is_favorite)
        return Response(
            {"updated_count": updated, "is_favorite": is_favorite},
            status=status.HTTP_200_OK,
        )


class PhotoBulkDeleteView(APIView):
    """Delete multiple photos from both the database and local disk storage."""

    def post(self, request):
        serializer = BulkPhotoIdsSerializer(data=request.data)
        serializer.is_valid(raise_exception=True)
        photo_ids = serializer.validated_data["photo_ids"]

        storage = StorageService()
        photos = list(
            Photo.objects.filter(id__in=photo_ids).only(
                "id", "source_type", "file_path", "thumb_300_path", "thumb_1080_path"
            )
        )
        snapshots = [
            (p.source_type, p.file_path, p.thumb_300_path, p.thumb_1080_path)
            for p in photos
        ]
        target_ids = [p.id for p in photos]

        with transaction.atomic():
            _, deleted_by_model = Photo.objects.filter(id__in=target_ids).delete()
            transaction.on_commit(
                lambda snaps=snapshots: [
                    storage.delete_photo_files(
                        type(
                            "_DeletedPhoto",
                            (),
                            {
                                "source_type": s[0],
                                "file_path": s[1],
                                "thumb_300_path": s[2],
                                "thumb_1080_path": s[3],
                            },
                        )()
                    )
                    for s in snaps
                ]
            )

        return Response(
            {"deleted_count": deleted_by_model.get("gallery.Photo", 0)},
            status=status.HTTP_200_OK,
        )


class PhotoThumbnailView(APIView):
    """Serve 300px or 1080px WebP thumbnails (falling back to original while processing)."""

    def get(self, request, photo_id, size):
        if size not in (settings.THUMB_SMALL_SIZE, settings.THUMB_LARGE_SIZE):
            raise Http404("Unsupported thumbnail size.")

        photo = get_object_or_404(Photo, id=photo_id)
        storage = StorageService()

        rel_thumb = (
            photo.thumb_300_path
            if size == settings.THUMB_SMALL_SIZE
            else photo.thumb_1080_path
        )
        if rel_thumb:
            try:
                thumb_path = storage.resolve_path(rel_thumb)
            except ValueError:
                thumb_path = None
            if thumb_path is not None and thumb_path.is_file():
                response = FileResponse(open(thumb_path, "rb"), content_type="image/webp")
                response["Cache-Control"] = "public, max-age=31536000, immutable"
                return response

        # Fallback to original if Celery thumbnail generation has not completed yet
        try:
            orig_path = storage.resolve_path(photo.file_path)
        except ValueError:
            raise Http404("Media file not found.")
        if not orig_path.is_file():
            raise Http404("Media file not found.")

        content_type, _ = mimetypes.guess_type(orig_path.name)
        response = FileResponse(
            open(orig_path, "rb"),
            content_type=content_type or "application/octet-stream",
        )
        response["Cache-Control"] = "no-store"
        return response


class PhotoOriginalView(APIView):
    """Serve the original uploaded photo for full-zoom inspection or file download."""

    def get(self, request, photo_id):
        photo = get_object_or_404(Photo, id=photo_id)
        storage = StorageService()
        try:
            orig_path = storage.resolve_path(photo.file_path)
        except ValueError:
            raise Http404("Original file not found.")
        if not orig_path.is_file():
            raise Http404("Original file not found.")

        as_attachment = request.query_params.get("download") in ("1", "true", "yes")
        content_type, _ = mimetypes.guess_type(photo.original_filename)
        return FileResponse(
            open(orig_path, "rb"),
            as_attachment=as_attachment,
            filename=photo.original_filename,
            content_type=content_type or "application/octet-stream",
        )


class AlbumListCreateView(generics.ListCreateAPIView):
    """Cursor-paginated album listing and album creation."""

    pagination_class = AlbumCursorPagination

    def get_queryset(self):
        return Album.objects.annotate(photo_count=Count("photos"))

    def get_serializer_class(self):
        if self.request.method == "POST":
            return AlbumCreateSerializer
        return AlbumSerializer

    def create(self, request, *args, **kwargs):
        serializer = self.get_serializer(data=request.data)
        serializer.is_valid(raise_exception=True)
        album = serializer.save()
        album_with_count = Album.objects.annotate(photo_count=Count("photos")).get(
            id=album.id
        )
        return Response(
            AlbumSerializer(album_with_count).data,
            status=status.HTTP_201_CREATED,
        )


class AlbumDetailView(APIView):
    """Retrieve, rename/update cover, or delete an album."""

    def get(self, request, album_id):
        album = get_object_or_404(
            Album.objects.annotate(photo_count=Count("photos")),
            id=album_id,
        )
        return Response(AlbumSerializer(album).data, status=status.HTTP_200_OK)

    def patch(self, request, album_id):
        album = get_object_or_404(Album, id=album_id)
        serializer = AlbumSerializer(album, data=request.data, partial=True)
        serializer.is_valid(raise_exception=True)
        serializer.save()
        album_with_count = Album.objects.annotate(photo_count=Count("photos")).get(
            id=album.id
        )
        return Response(AlbumSerializer(album_with_count).data, status=status.HTTP_200_OK)

    def delete(self, request, album_id):
        album = get_object_or_404(Album, id=album_id)
        album.delete()
        return Response(status=status.HTTP_204_NO_CONTENT)


class AlbumPhotosView(APIView):
    """Add or remove photos from an album."""

    def post(self, request, album_id):
        album = get_object_or_404(Album, id=album_id)
        serializer = AlbumPhotosActionSerializer(data=request.data)
        serializer.is_valid(raise_exception=True)

        photo_ids = serializer.validated_data["photo_ids"]
        action = serializer.validated_data["action"]
        photos = list(Photo.objects.filter(id__in=photo_ids))

        if action == "add":
            album.photos.add(*photos)
            if album.cover_photo_id is None and photos:
                album.cover_photo = photos[0]
                album.save(update_fields=["cover_photo"])
        else:
            album.photos.remove(*photos)
            if album.cover_photo_id and any(p.id == album.cover_photo_id for p in photos):
                album.cover_photo = album.photos.first()
                album.save(update_fields=["cover_photo"])

        album_with_count = Album.objects.annotate(photo_count=Count("photos")).get(
            id=album.id
        )
        return Response(AlbumSerializer(album_with_count).data, status=status.HTTP_200_OK)


class PhotoReprocessView(APIView):
    """Re-enqueue failed, pending, or selected photos for AI pipeline processing."""

    def post(self, request):
        serializer = PhotoReprocessSerializer(data=request.data)
        serializer.is_valid(raise_exception=True)

        photo_ids = serializer.validated_data.get("photo_ids")
        statuses = serializer.validated_data.get("statuses")
        reprocess_all = serializer.validated_data.get("all", False)

        qs = Photo.objects.filter(media_status=Photo.MediaStatus.COMPLETED)
        if photo_ids:
            qs = qs.filter(id__in=photo_ids)
        elif not reprocess_all:
            target_statuses = statuses or [
                Photo.AIStatus.FAILED,
                Photo.AIStatus.PENDING,
            ]
            qs = qs.filter(ai_status__in=target_statuses)

        target_ids = [str(pid) for pid in qs.values_list("id", flat=True)]
        if not target_ids:
            return Response(
                {"queued_count": 0},
                status=status.HTTP_202_ACCEPTED,
            )

        enable_faces = (
            getattr(settings, "AI_ENABLE_FACES", True)
            or getattr(settings, "AI_ENABLE_SEMANTIC", True)
            or getattr(settings, "AI_ENABLE_CAPTION", False)
        )
        enable_ocr = getattr(settings, "AI_ENABLE_OCR", True)

        if not enable_faces and not enable_ocr:
            Photo.objects.filter(id__in=target_ids).update(
                face_status=Photo.AIStatus.COMPLETED,
                ocr_status=Photo.AIStatus.COMPLETED,
                ai_status=Photo.AIStatus.COMPLETED,
                ai_error="",
            )
            return Response(
                {"queued_count": 0, "skipped_reason": "all_ai_stages_disabled"},
                status=status.HTTP_200_OK,
            )

        with transaction.atomic():
            update_fields = {
                "ai_status": Photo.AIStatus.PENDING,
                "ai_error": "",
            }
            if enable_faces:
                update_fields["face_status"] = Photo.AIStatus.PENDING
            if enable_ocr:
                update_fields["ocr_status"] = Photo.AIStatus.PENDING
            for idx in range(0, len(target_ids), 500):
                Photo.objects.filter(id__in=target_ids[idx : idx + 500]).update(
                    **update_fields
                )

            def _enqueue(ids=target_ids):
                for pid in ids:
                    if enable_faces:
                        run_faces_for_photo.delay(pid)
                    if enable_ocr:
                        run_ocr_for_photo.delay(pid)

            transaction.on_commit(_enqueue)

        payload = {"queued_count": len(target_ids)}
        if len(target_ids) <= 100:
            payload["photo_ids"] = target_ids
        return Response(payload, status=status.HTTP_202_ACCEPTED)


class PersonClusterListView(generics.ListAPIView):
    """Cursor-paginated listing of detected people with photo and face counts."""

    serializer_class = PersonClusterSerializer
    pagination_class = PersonCursorPagination

    def get_queryset(self):
        return (
            PersonCluster.objects.annotate(
                face_count=Count("faces", distinct=True),
                photo_count=Count("faces__photo", distinct=True),
            )
            .filter(face_count__gt=0)
            .order_by("-photo_count", "-created_at", "-id")
        )


class PersonClusterDetailView(APIView):
    """Retrieve, rename, or remove a PersonCluster and its detected faces."""

    def get(self, request, cluster_id):
        cluster = get_object_or_404(
            PersonCluster.objects.annotate(
                face_count=Count("faces", distinct=True),
                photo_count=Count("faces__photo", distinct=True),
            ),
            id=cluster_id,
        )
        return Response(PersonClusterSerializer(cluster).data, status=status.HTTP_200_OK)

    def patch(self, request, cluster_id):
        cluster = get_object_or_404(PersonCluster, id=cluster_id)
        serializer = PersonClusterSerializer(cluster, data=request.data, partial=True)
        serializer.is_valid(raise_exception=True)

        new_name = (serializer.validated_data.get("name") or "").strip()
        if "name" in serializer.validated_data and new_name:
            existing_target = (
                PersonCluster.objects.filter(name__iexact=new_name)
                .exclude(id=cluster.id)
                .first()
            )
            if existing_target is not None:
                try:
                    merged = merge_person_clusters(
                        target_cluster_id=str(existing_target.id),
                        source_cluster_ids=[str(cluster.id)],
                    )
                except PersonCluster.DoesNotExist:
                    raise Http404("PersonCluster no longer exists.")
                updated = PersonCluster.objects.annotate(
                    face_count=Count("faces", distinct=True),
                    photo_count=Count("faces__photo", distinct=True),
                ).get(id=merged.id)
                return Response(
                    PersonClusterSerializer(updated).data,
                    status=status.HTTP_200_OK,
                )

        serializer.save()
        updated = PersonCluster.objects.annotate(
            face_count=Count("faces", distinct=True),
            photo_count=Count("faces__photo", distinct=True),
        ).get(id=cluster.id)
        return Response(PersonClusterSerializer(updated).data, status=status.HTTP_200_OK)

    def delete(self, request, cluster_id):
        cluster = get_object_or_404(PersonCluster, id=cluster_id)
        with transaction.atomic():
            cluster.cover_face = None
            cluster.save(update_fields=["cover_face"])
            Face.objects.filter(cluster=cluster).delete()
            cluster.delete()
        return Response(status=status.HTTP_204_NO_CONTENT)


class PersonClusterBulkDeleteView(APIView):
    """Remove multiple PersonClusters and their detected Face records (photos stay intact)."""

    def post(self, request):
        serializer = PersonClusterBulkDeleteSerializer(data=request.data)
        serializer.is_valid(raise_exception=True)
        cluster_ids = serializer.validated_data["cluster_ids"]

        with transaction.atomic():
            clusters_qs = PersonCluster.objects.filter(id__in=cluster_ids)
            clusters_qs.update(cover_face=None)
            deleted_faces, _ = Face.objects.filter(cluster_id__in=cluster_ids).delete()
            deleted_clusters, _ = clusters_qs.delete()

        return Response(
            {
                "deleted_count": deleted_clusters,
                "deleted_faces": deleted_faces,
            },
            status=status.HTTP_200_OK,
        )


class PersonClusterMergeView(APIView):
    """Merge multiple PersonClusters into a single target PersonCluster."""

    def post(self, request):
        serializer = PersonClusterMergeSerializer(data=request.data)
        serializer.is_valid(raise_exception=True)
        target_id = str(serializer.validated_data["target_cluster_id"])
        source_ids = [str(s) for s in serializer.validated_data["source_cluster_ids"]]

        get_object_or_404(PersonCluster, id=target_id)
        try:
            merged = merge_person_clusters(target_id, source_ids)
        except PersonCluster.DoesNotExist:
            raise Http404("Target PersonCluster not found.")
        updated = PersonCluster.objects.annotate(
            face_count=Count("faces", distinct=True),
            photo_count=Count("faces__photo", distinct=True),
        ).get(id=merged.id)
        return Response(PersonClusterSerializer(updated).data, status=status.HTTP_200_OK)


class FaceCropView(APIView):
    """Serve a cached, padded 180x180 WebP crop for a detected Face."""

    def get(self, request, face_id):
        face = get_object_or_404(
            Face.objects.select_related("photo").only(
                "id",
                "bbox",
                "photo__id",
                "photo__thumb_1080_path",
                "photo__file_path",
            ),
            id=face_id,
        )
        photo = face.photo
        storage = StorageService()

        cache_rel = storage.get_face_crop_relative_path(str(face.id))
        cache_path = storage.resolve_path(cache_rel)
        if cache_path.is_file():
            response = FileResponse(open(cache_path, "rb"), content_type="image/webp")
            response["Cache-Control"] = "public, max-age=86400"
            return response

        # Use the same image resolution that AI detection ran on (1080px thumb or original)
        source_path = None
        if photo.thumb_1080_path:
            try:
                candidate = storage.resolve_path(photo.thumb_1080_path)
                if candidate.is_file():
                    source_path = candidate
            except ValueError:
                pass
        if source_path is None:
            try:
                candidate = storage.resolve_path(photo.file_path)
                if candidate.is_file():
                    source_path = candidate
            except ValueError:
                pass

        if source_path is None:
            raise Http404("Source photo for face crop not found.")

        bbox = face.bbox or {}
        try:
            with Image.open(source_path) as img:
                oriented = ImageOps.exif_transpose(img).convert("RGB")
                w, h = oriented.size
                x1 = float(bbox.get("x1", 0))
                y1 = float(bbox.get("y1", 0))
                x2 = float(bbox.get("x2", w))
                y2 = float(bbox.get("y2", h))

                bw = max(1.0, x2 - x1)
                bh = max(1.0, y2 - y1)
                pad_x = bw * 0.25
                pad_y = bh * 0.25

                left = max(0, min(w - 1, int(x1 - pad_x)))
                top = max(0, min(h - 1, int(y1 - pad_y)))
                right = max(left + 1, min(w, int(x2 + pad_x)))
                bottom = max(top + 1, min(h, int(y2 + pad_y)))

                cropped = oriented.crop((left, top, right, bottom))
                cropped.thumbnail((180, 180), Image.Resampling.LANCZOS)

                buf = io.BytesIO()
                cropped.save(buf, format="WEBP", quality=82)
                crop_bytes = buf.getvalue()
        except Exception as exc:
            logger.warning("Failed generating face crop for %s: %s", face_id, exc)
            raise Http404("Unable to generate face crop.")

        try:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            tmp_cache = cache_path.with_suffix(".tmp")
            tmp_cache.write_bytes(crop_bytes)
            tmp_cache.replace(cache_path)
        except OSError as exc:
            logger.debug("Could not cache face crop %s: %s", cache_path, exc)

        response = HttpResponse(crop_bytes, content_type="image/webp")
        response["Cache-Control"] = "public, max-age=86400"
        return response


class PhotoSemanticSearchView(APIView):
    """Natural-language semantic photo search using pgvector HNSW cosine distance."""

    def get(self, request):
        query = (request.query_params.get("q") or "").strip()[:256]
        if not query:
            return Response(
                {"detail": "Query parameter 'q' is required."},
                status=status.HTTP_400_BAD_REQUEST,
            )

        try:
            limit = min(max(1, int(request.query_params.get("limit", 40))), 200)
        except (TypeError, ValueError):
            limit = 40

        default_min_sim = float(getattr(settings, "SEMANTIC_MIN_SIMILARITY", 0.09))
        min_similarity = _parse_min_similarity(
            request.query_params.get("min_similarity"),
            default=default_min_sim,
        )

        embed_result = get_semantic_embedder().embed_text(query)
        if not embed_result.vector:
            return Response(
                {"query": query, "results": []},
                status=status.HTTP_200_OK,
            )

        max_distance = max(0.0, 1.0 - min_similarity)
        matches = list(
            Photo.objects.filter(semantic_embedding__isnull=False)
            .annotate(
                distance=CosineDistance("semantic_embedding", embed_result.vector)
            )
            .filter(distance__lte=max_distance)
            .order_by("distance")[:limit]
        )

        serialized = PhotoSerializer(matches, many=True).data
        for item, photo_obj in zip(serialized, matches):
            item["similarity"] = round(max(0.0, 1.0 - float(photo_obj.distance)), 4)

        return Response(
            {"query": query, "results": serialized},
            status=status.HTTP_200_OK,
        )


def _apply_common_user_filters(qs, params):
    """Apply standard gallery sidebar/toolbar filters to a Photo queryset."""
    favorite_param = params.get("favorite")
    if favorite_param in ("true", "1", "yes"):
        qs = qs.filter(is_favorite=True)
    elif favorite_param in ("false", "0", "no"):
        qs = qs.filter(is_favorite=False)

    has_text_param = params.get("has_text")
    if has_text_param in ("true", "1", "yes"):
        qs = qs.filter(has_text=True)
    elif has_text_param in ("false", "0", "no"):
        qs = qs.filter(has_text=False)

    has_faces_param = params.get("has_faces")
    if has_faces_param in ("true", "1", "yes"):
        qs = qs.filter(faces__isnull=False).distinct()
    elif has_faces_param in ("false", "0", "no"):
        qs = qs.filter(faces__isnull=True)

    persons_param = (params.get("persons") or "").strip()
    if persons_param:
        person_ids = [p.strip() for p in persons_param.split(",") if p.strip()]
        for pid in person_ids:
            try:
                uuid.UUID(pid)
            except ValueError:
                return qs.none()
            qs = qs.filter(faces__cluster_id=pid)
        qs = qs.distinct()

    album_id = (params.get("album") or "").strip()
    if album_id:
        try:
            uuid.UUID(album_id)
            qs = qs.filter(albums__id=album_id)
        except ValueError:
            return qs.none()

    folder_param = (params.get("folder") or "").strip()
    if folder_param:
        qs = qs.filter(relative_source_path__icontains=folder_param)

    date_from = (params.get("date_from") or "").strip()
    if date_from:
        parsed_dt = parse_datetime(date_from)
        if parsed_dt is None:
            parsed_d = parse_date(date_from)
            if parsed_d is not None:
                parsed_dt = datetime.combine(parsed_d, dt_time.min, tzinfo=dt_timezone.utc)
        if parsed_dt is not None:
            if timezone.is_naive(parsed_dt):
                parsed_dt = timezone.make_aware(parsed_dt, dt_timezone.utc)
            qs = qs.filter(effective_date__gte=parsed_dt)

    date_to = (params.get("date_to") or "").strip()
    if date_to:
        parsed_dt = parse_datetime(date_to)
        if parsed_dt is None:
            parsed_d = parse_date(date_to)
            if parsed_d is not None:
                parsed_dt = datetime.combine(parsed_d, dt_time.max, tzinfo=dt_timezone.utc)
        if parsed_dt is not None:
            if timezone.is_naive(parsed_dt):
                parsed_dt = timezone.make_aware(parsed_dt, dt_timezone.utc)
            qs = qs.filter(effective_date__lte=parsed_dt)

    return qs


class PhotoHybridSearchView(APIView):
    """
    Two-phase funnel search (Write-Time cheap indexes -> Read-Time Intent + Hard SQL Filter
    + 4-channel Hybrid Retrieval + RRF -> Async Conditional On-Demand VLM + Lazy Cache).
    """

    def get(self, request):
        from apps.ai_pipeline.search import (
            INTENT_EXACT_FILTER,
            INTENT_VLM_REASONING,
            apply_parsed_hard_filters,
            create_vlm_search_session,
            parse_query_and_intent,
            run_hybrid_retrieval,
        )
        from apps.ai_pipeline.tasks import run_vlm_on_demand

        query = (request.query_params.get("q") or "").strip()[:256]
        if not query:
            return Response(
                {"detail": "Query parameter 'q' is required."},
                status=status.HTTP_400_BAD_REQUEST,
            )

        try:
            limit = min(max(1, int(request.query_params.get("limit", 30))), 100)
        except (TypeError, ValueError):
            limit = 30

        deep_vlm = request.query_params.get("deep_vlm", "false").lower() in (
            "1",
            "true",
            "yes",
        )
        min_sim_raw = request.query_params.get("min_similarity")
        min_similarity = (
            _parse_min_similarity(min_sim_raw, default=float(getattr(settings, "SEMANTIC_MIN_SIMILARITY", 0.09)))
            if min_sim_raw is not None
            else None
        )

        # Stage 1: Parse structured filters & classify intent
        parsed = parse_query_and_intent(query)

        # Stage 2: Hard SQL pre-filtering
        qs = Photo.objects.annotate(effective_date=Coalesce("taken_at", "created_at"))
        qs = _apply_common_user_filters(qs, request.query_params)
        qs = apply_parsed_hard_filters(qs, parsed)

        if parsed.intent == INTENT_EXACT_FILTER:
            photos = list(qs.order_by("-effective_date", "-id")[:limit])
            serialized = PhotoSerializer(photos, many=True).data
            return Response(
                {
                    "query": query,
                    "intent": parsed.intent,
                    "parsed": parsed.to_metadata(),
                    "vlm_status": "idle",
                    "vlm_session_id": None,
                    "vlm_answer": None,
                    "results": serialized,
                },
                status=status.HTTP_200_OK,
            )

        # Stage 3 & 4: Multi-channel retrieval + RRF fusion
        semantic_warning = None
        if not getattr(settings, "AI_ENABLE_SEMANTIC", True):
            semantic_warning = (
                "Semantic search is disabled (AI_ENABLE_SEMANTIC=False). "
                "Enable it in .env and run `python manage.py backfill_semantic --enqueue`."
            )
            logger.warning("Hybrid search requested while AI_ENABLE_SEMANTIC=False (query=%r)", query)
        elif not Photo.objects.filter(semantic_embedding__isnull=False).exists():
            semantic_warning = (
                "No semantic embeddings are indexed yet. "
                "Run `python manage.py backfill_semantic --enqueue` after media processing completes."
            )
            logger.warning("Hybrid search requested with zero semantic embeddings (query=%r)", query)

        candidates, _ = run_hybrid_retrieval(
            qs,
            parsed,
            min_similarity=min_similarity,
            top_k=limit,
        )
        candidate_ids = [c.photo_id for c in candidates]
        photos_by_id = {
            str(p.id): p for p in Photo.objects.filter(id__in=candidate_ids)
        }
        ordered_photos = [
            photos_by_id[cid] for cid in candidate_ids if cid in photos_by_id
        ]
        cand_map = {c.photo_id: c for c in candidates}

        serialized = PhotoSerializer(ordered_photos, many=True).data
        for item in serialized:
            c = cand_map.get(item["id"])
            if c is not None:
                item["similarity"] = c.visual_sim
                item["rrf_score"] = c.rrf_score
                item["match_channels"] = c.channels

        # Stage 5: Conditional Async On-Demand VLM (only for reasoning or explicit deep_vlm)
        vlm_enabled = getattr(settings, "VLM_ON_DEMAND_ENABLED", True)
        max_vlm = int(getattr(settings, "VLM_MAX_CANDIDATES", 8))

        should_run_vlm = (
            vlm_enabled
            and len(candidate_ids) > 0
            and (parsed.intent == INTENT_VLM_REASONING or deep_vlm)
        )

        vlm_session_id = None
        vlm_status = "idle"
        if should_run_vlm:
            shortlist = candidate_ids[:max_vlm]
            vlm_session_id = create_vlm_search_session(
                query=query,
                intent=parsed.intent,
                candidate_ids=candidate_ids,
                shortlist_ids=shortlist,
                parsed_meta=parsed.to_metadata(),
            )
            vlm_status = "pending"
            run_vlm_on_demand.delay(
                vlm_session_id,
                query,
                shortlist,
                candidate_ids,
                parsed.intent,
            )

        payload = {
            "query": query,
            "intent": parsed.intent,
            "parsed": parsed.to_metadata(),
            "vlm_status": vlm_status,
            "vlm_session_id": vlm_session_id,
            "vlm_answer": None,
            "results": serialized,
        }
        if semantic_warning:
            payload["warning"] = semantic_warning

        return Response(payload, status=status.HTTP_200_OK)


class PhotoHybridSearchSessionView(APIView):
    """Poll Redis session for async Stage 5 on-demand VLM reranking & explanation."""

    def get(self, request, session_id: str):
        from apps.ai_pipeline.search import get_vlm_search_session

        session = get_vlm_search_session(session_id)
        if session is None:
            return Response(
                {"detail": "Search session not found or expired."},
                status=status.HTTP_404_NOT_FOUND,
            )

        photo_ids = session.get("photo_ids") or []
        vlm_details = session.get("vlm_details") or {}
        photos_by_id = {
            str(p.id): p for p in Photo.objects.filter(id__in=photo_ids)
        }
        ordered_photos = [photos_by_id[pid] for pid in photo_ids if pid in photos_by_id]
        serialized = PhotoSerializer(ordered_photos, many=True).data
        for item in serialized:
            detail = vlm_details.get(item["id"])
            if detail:
                item["vlm_match"] = detail.get("matches")
                item["vlm_answer"] = detail.get("answer")
                item["vlm_confidence"] = detail.get("confidence")

        return Response(
            {
                "session_id": session_id,
                "status": session.get("status", "pending"),
                "query": session.get("query", ""),
                "intent": session.get("intent", ""),
                "parsed": session.get("parsed", {}),
                "vlm_used": bool(session.get("vlm_used", False)),
                "vlm_answer": session.get("summary_answer"),
                "matched_count": session.get("matched_count", 0),
                "error": session.get("error", ""),
                "results": serialized,
            },
            status=status.HTTP_200_OK,
        )


def _compute_dhash_bits(image_path: Path) -> int | None:
    """Compute a 64-bit difference hash (dHash) for fast perceptual similarity."""
    if not image_path.is_file():
        return None
    try:
        with Image.open(image_path) as img:
            gray = ImageOps.exif_transpose(img).convert("L").resize(
                (9, 8), Image.Resampling.LANCZOS
            )
            pixels = list(gray.getdata())
    except Exception as exc:
        logger.debug("Skipping unreadable image %s during dHash: %s", image_path, exc)
        return None
    bits = 0
    for row in range(8):
        offset = row * 9
        for col in range(8):
            bits = (bits << 1) | (1 if pixels[offset + col] > pixels[offset + col + 1] else 0)
    return bits


def _dhash_similarity(h1: int, h2: int) -> float:
    return 1.0 - ((h1 ^ h2).bit_count() / 64.0)


class SimilarFramesView(APIView):
    """Group consecutive shots with high similarity (stored dHash, semantic cosine, or safe dHash fallback)."""

    def get(self, request):
        import numpy as np

        default_threshold = float(
            getattr(settings, "SIMILAR_FRAMES_THRESHOLD", 0.90)
        )
        try:
            threshold = float(request.query_params.get("threshold", default_threshold))
            if not math.isfinite(threshold):
                threshold = default_threshold
        except (TypeError, ValueError):
            threshold = default_threshold
        threshold = max(0.5, min(0.999, threshold))

        # Fetch lightweight metadata first without transferring all 768-d vectors or EXIF blobs
        max_scan = int(getattr(settings, "SIMILAR_FRAMES_MAX_SCAN", 5000))
        rows = list(
            Photo.objects.annotate(effective_date=Coalesce("taken_at", "created_at"))
            .only(
                "id",
                "dhash_hex",
                "thumb_300_path",
                "file_path",
                "taken_at",
                "created_at",
            )
            .order_by("effective_date", "id")[:max_scan]
        )

        # Prefer precomputed 64-bit dHash when available for the majority of photos
        dhash_ready = []
        dhash_vals: list[int] = []
        for p in rows:
            if p.dhash_hex:
                try:
                    dhash_vals.append(int(p.dhash_hex, 16))
                    dhash_ready.append(p)
                except ValueError:
                    pass

        use_semantic = len(dhash_ready) < max(2, len(rows) // 2)
        if use_semantic:
            embedded_photos = list(
                Photo.objects.filter(semantic_embedding__isnull=False)
                .annotate(effective_date=Coalesce("taken_at", "created_at"))
                .only("id", "semantic_embedding", "taken_at", "created_at")
                .order_by("effective_date", "id")[:max_scan]
            )
            if len(embedded_photos) >= max(2, len(rows) // 2):
                photos = embedded_photos
                vectors = []
                for photo in photos:
                    vec = np.asarray(photo.semantic_embedding, dtype=np.float32)
                    norm = float(np.linalg.norm(vec))
                    vectors.append(vec / norm if (np.isfinite(norm) and norm > 0) else vec)

                def similarity_fn(i: int, j: int) -> float:
                    return float(np.dot(vectors[i], vectors[j]))
            else:
                use_semantic = False

        if not use_semantic:
            storage = StorageService()
            photos = []
            hashes: list[int] = []
            for photo in rows:
                h = None
                if photo.dhash_hex:
                    try:
                        h = int(photo.dhash_hex, 16)
                    except ValueError:
                        h = None
                if h is None:
                    rel = photo.thumb_300_path or photo.file_path
                    try:
                        h = _compute_dhash_bits(storage.resolve_path(rel))
                    except ValueError:
                        h = None
                if h is not None:
                    photos.append(photo)
                    hashes.append(h)

            if len(photos) < 2:
                return Response(
                    {"threshold": threshold, "group_count": 0, "groups": []},
                    status=status.HTTP_200_OK,
                )

            def similarity_fn(i: int, j: int) -> float:
                return _dhash_similarity(hashes[i], hashes[j])

        groups_raw: list[tuple[list[Photo], list[float]]] = []
        current_group: list[Photo] = [photos[0]]
        current_sims: list[float] = []

        for idx in range(1, len(photos)):
            sim = similarity_fn(idx - 1, idx)
            if sim >= threshold:
                current_group.append(photos[idx])
                current_sims.append(sim)
            else:
                if len(current_group) >= 2:
                    groups_raw.append((current_group, current_sims))
                current_group = [photos[idx]]
                current_sims = []

        if len(current_group) >= 2:
            groups_raw.append((current_group, current_sims))

        # Re-hydrate only matched group photo IDs for serialization
        matched_ids = [p.id for gp, _ in groups_raw for p in gp]
        hydrated = {
            p.id: p
            for p in Photo.objects.filter(id__in=matched_ids).defer("semantic_embedding")
        }

        serialized_groups = []
        for g_idx, (group_photos, sims) in enumerate(groups_raw):
            avg_sim = sum(sims) / len(sims) if sims else threshold
            hydrated_group = [hydrated[p.id] for p in group_photos if p.id in hydrated]
            if len(hydrated_group) < 2:
                continue
            serialized_groups.append(
                {
                    "group_id": f"group-{g_idx + 1}",
                    "avg_similarity": round(avg_sim, 4),
                    "photos": PhotoSerializer(hydrated_group, many=True).data,
                }
            )

        return Response(
            {
                "threshold": threshold,
                "group_count": len(serialized_groups),
                "groups": serialized_groups,
            },
            status=status.HTTP_200_OK,
        )


class GalleryAIStatusView(APIView):
    """Return aggregate background media and AI processing counts for live UI progress."""

    def get(self, request):
        counts = Photo.objects.aggregate(
            total=Count("id"),
            media_pending=Count(
                "id",
                filter=Q(
                    media_status__in=[
                        Photo.MediaStatus.PENDING,
                        Photo.MediaStatus.PROCESSING,
                    ]
                ),
            ),
            media_failed=Count("id", filter=Q(media_status=Photo.MediaStatus.FAILED)),
            pending=Count("id", filter=Q(ai_status=Photo.AIStatus.PENDING)),
            processing=Count("id", filter=Q(ai_status=Photo.AIStatus.PROCESSING)),
            completed=Count("id", filter=Q(ai_status=Photo.AIStatus.COMPLETED)),
            failed=Count("id", filter=Q(ai_status=Photo.AIStatus.FAILED)),
            semantic_missing=Count("id", filter=Q(semantic_embedding__isnull=True)),
        )
        counts["semantic_enabled"] = bool(
            getattr(settings, "AI_ENABLE_SEMANTIC", True)
        )
        return Response(counts, status=status.HTTP_200_OK)


class PersonClusterReclusterView(APIView):
    """Re-cluster faces at the configured or provided distance threshold under lock."""

    def post(self, request):
        from apps.ai_pipeline.tasks import CLUSTER_LOCK_KEY

        serializer = PersonClusterReclusterSerializer(data=request.data)
        serializer.is_valid(raise_exception=True)
        threshold = serializer.validated_data.get("threshold")
        reset_all = serializer.validated_data.get("reset_all", False)

        lock = None
        try:
            client = get_redis_client()
            lock = client.lock(CLUSTER_LOCK_KEY, timeout=300, blocking_timeout=0)
            if not lock.acquire(blocking=False):
                return Response(
                    {"detail": "Face clustering is already running. Please retry shortly."},
                    status=status.HTTP_409_CONFLICT,
                )
        except redis.RedisError as exc:
            logger.warning("Redis lock unavailable for recluster endpoint: %s", exc)
            lock = None

        try:
            summary = recluster_all_faces(
                distance_threshold=threshold,
                reset_all=reset_all,
            )
        finally:
            if lock is not None:
                try:
                    lock.release()
                except redis.RedisError as exc:
                    logger.warning("Failed releasing cluster lock after recluster: %s", exc)

        return Response(summary, status=status.HTTP_200_OK)


class LibraryScanStatusView(APIView):
    """Return discovered host photo directories and latest background scan progress."""

    def get(self, request):
        return Response(get_scan_state(), status=status.HTTP_200_OK)


class LibraryScanTriggerView(APIView):
    """Enqueue an asynchronous scan of auto-discovered host photo directories."""

    def post(self, request):
        roots = discover_photo_roots()
        task = scan_local_library_task.delay(force=True)
        return Response(
            {
                "status": "queued",
                "task_id": str(task.id),
                "discovered_roots": [
                    {"label": root.label, "path": str(root.path)} for root in roots
                ],
            },
            status=status.HTTP_202_ACCEPTED,
        )


class GalleryFilterOptionsView(APIView):
    """Return available years, top folders, and camera models for gallery filter UI (cached 60s)."""

    CACHE_KEY = "gallery:filter_options:v1"
    CACHE_TTL = 60

    def get(self, request):
        try:
            client = get_redis_client(decode_responses=True)
            cached = client.get(self.CACHE_KEY)
            if cached:
                return Response(json.loads(cached), status=status.HTTP_200_OK)
        except Exception:
            client = None

        years = [
            {"year": row["year"], "count": row["count"]}
            for row in (
                Photo.objects.annotate(effective_date=Coalesce("taken_at", "created_at"))
                .annotate(year=ExtractYear("effective_date"))
                .filter(year__isnull=False)
                .values("year")
                .annotate(count=Count("id"))
                .order_by("-year")
            )
        ]

        folders = [
            {"folder": row["top_folder"], "count": row["count"]}
            for row in (
                Photo.objects.filter(relative_source_path__contains="/")
                .annotate(
                    top_folder=Func(
                        F("relative_source_path"),
                        Value("/"),
                        Value(1),
                        function="split_part",
                        output_field=CharField(),
                    )
                )
                .exclude(top_folder="")
                .values("top_folder")
                .annotate(count=Count("id"))
                .order_by("-count")[:20]
            )
        ]

        cameras = [
            {"camera": row["camera_model"], "count": row["count"]}
            for row in (
                Photo.objects.annotate(
                    camera_model=Coalesce(
                        NullIf(KeyTextTransform("Model", "exif_data"), Value("", output_field=TextField()), output_field=TextField()),
                        NullIf(KeyTextTransform("Make", "exif_data"), Value("", output_field=TextField()), output_field=TextField()),
                        output_field=TextField(),
                    )
                )
                .filter(camera_model__isnull=False)
                .exclude(camera_model="")
                .values("camera_model")
                .annotate(count=Count("id"))
                .order_by("-count")[:20]
            )
        ]

        payload = {
            "years": years,
            "folders": folders,
            "cameras": cameras,
        }
        if client is not None:
            try:
                client.setex(self.CACHE_KEY, self.CACHE_TTL, json.dumps(payload))
            except Exception:
                pass

        return Response(payload, status=status.HTTP_200_OK)
