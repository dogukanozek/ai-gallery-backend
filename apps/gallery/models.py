import uuid

from django.conf import settings
from django.contrib.postgres.indexes import GinIndex
from django.db import models
from django.db.models import F
from django.db.models.functions import Coalesce
from pgvector.django import HnswIndex, VectorField


class Photo(models.Model):
    """Represents an imported photo and its media/AI processing metadata."""

    class AIStatus(models.TextChoices):
        PENDING = "PENDING", "Pending"
        PROCESSING = "PROCESSING", "Processing"
        COMPLETED = "COMPLETED", "Completed"
        FAILED = "FAILED", "Failed"

    class MediaStatus(models.TextChoices):
        PENDING = "PENDING", "Pending"
        PROCESSING = "PROCESSING", "Processing"
        COMPLETED = "COMPLETED", "Completed"
        FAILED = "FAILED", "Failed"

    class SourceType(models.TextChoices):
        UPLOAD = "UPLOAD", "Uploaded"
        LOCAL_SCAN = "LOCAL_SCAN", "Local Scan"

    id = models.UUIDField(primary_key=True, default=uuid.uuid4, editable=False)
    owner = models.ForeignKey(
        settings.AUTH_USER_MODEL,
        on_delete=models.SET_NULL,
        null=True,
        blank=True,
        related_name="photos",
    )
    source_type = models.CharField(
        max_length=20,
        choices=SourceType.choices,
        default=SourceType.UPLOAD,
        db_index=True,
    )
    original_filename = models.CharField(max_length=512)
    relative_source_path = models.CharField(max_length=1024, blank=True, default="")
    file_path = models.CharField(max_length=1024)
    source_mtime_ns = models.BigIntegerField(null=True, blank=True)
    thumb_300_path = models.CharField(max_length=1024, blank=True, default="")
    thumb_1080_path = models.CharField(max_length=1024, blank=True, default="")
    blurhash = models.CharField(max_length=128, blank=True, default="")
    sha256 = models.CharField(max_length=64, unique=True)
    file_size = models.BigIntegerField(default=0)
    width = models.PositiveIntegerField(null=True, blank=True)
    height = models.PositiveIntegerField(null=True, blank=True)
    dhash_hex = models.CharField(max_length=16, blank=True, default="")
    taken_at = models.DateTimeField(null=True, blank=True, db_index=True)
    exif_data = models.JSONField(default=dict, blank=True)
    is_favorite = models.BooleanField(default=False, db_index=True)
    has_text = models.BooleanField(default=False, db_index=True)
    ocr_text = models.TextField(blank=True, default="")
    ai_caption = models.TextField(blank=True, default="")
    semantic_embedding = VectorField(dimensions=768, null=True, blank=True)
    media_status = models.CharField(
        max_length=20,
        choices=MediaStatus.choices,
        default=MediaStatus.PENDING,
        db_index=True,
    )
    media_error = models.TextField(blank=True, default="")
    media_retry_count = models.PositiveSmallIntegerField(default=0)
    media_last_retry_at = models.DateTimeField(null=True, blank=True)
    semantic_retry_count = models.PositiveSmallIntegerField(default=0)
    face_status = models.CharField(
        max_length=20,
        choices=AIStatus.choices,
        default=AIStatus.PENDING,
        db_index=True,
    )
    ocr_status = models.CharField(
        max_length=20,
        choices=AIStatus.choices,
        default=AIStatus.PENDING,
        db_index=True,
    )
    ai_status = models.CharField(
        max_length=20,
        choices=AIStatus.choices,
        default=AIStatus.PENDING,
        db_index=True,
    )
    ai_error = models.TextField(blank=True, default="")
    created_at = models.DateTimeField(auto_now_add=True, db_index=True)

    class Meta:
        ordering = ["-taken_at", "-created_at"]
        indexes = [
            models.Index(fields=["-taken_at", "-created_at"]),
            models.Index(
                Coalesce("taken_at", "created_at").desc(),
                F("id").desc(),
                name="photo_effective_date_id_idx",
            ),
            GinIndex(
                fields=["original_filename"],
                name="photo_filename_trgm_gin_idx",
                opclasses=["gin_trgm_ops"],
            ),
            GinIndex(
                fields=["ocr_text"],
                name="photo_ocr_trgm_gin_idx",
                opclasses=["gin_trgm_ops"],
            ),
            GinIndex(
                fields=["ai_caption"],
                name="photo_caption_trgm_gin_idx",
                opclasses=["gin_trgm_ops"],
            ),
            HnswIndex(
                name="photo_semantic_hnsw_idx",
                fields=["semantic_embedding"],
                m=16,
                ef_construction=64,
                opclasses=["vector_cosine_ops"],
            ),
        ]

    def __str__(self) -> str:
        return f"{self.original_filename} ({self.sha256[:8]})"


class Album(models.Model):
    """Represents a user-created collection of photos."""

    id = models.UUIDField(primary_key=True, default=uuid.uuid4, editable=False)
    owner = models.ForeignKey(
        settings.AUTH_USER_MODEL,
        on_delete=models.SET_NULL,
        null=True,
        blank=True,
        related_name="albums",
    )
    title = models.CharField(max_length=255)
    cover_photo = models.ForeignKey(
        Photo,
        on_delete=models.SET_NULL,
        null=True,
        blank=True,
        related_name="cover_for_albums",
    )
    photos = models.ManyToManyField(
        Photo,
        related_name="albums",
        blank=True,
    )
    created_at = models.DateTimeField(auto_now_add=True, db_index=True)

    class Meta:
        ordering = ["-created_at", "-id"]

    def __str__(self) -> str:
        return self.title
