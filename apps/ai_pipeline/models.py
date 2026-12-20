import uuid

from django.conf import settings
from django.contrib.postgres.indexes import GinIndex
from django.contrib.postgres.search import SearchVector
from django.db import models
from pgvector.django import HnswIndex, VectorField


class PersonCluster(models.Model):
    """Represents a cluster of similar detected faces belonging to one person."""

    id = models.UUIDField(primary_key=True, default=uuid.uuid4, editable=False)
    owner = models.ForeignKey(
        settings.AUTH_USER_MODEL,
        on_delete=models.SET_NULL,
        null=True,
        blank=True,
        related_name="person_clusters",
    )
    name = models.CharField(max_length=255, null=True, blank=True)
    cover_face = models.ForeignKey(
        "Face",
        on_delete=models.SET_NULL,
        null=True,
        blank=True,
        related_name="cover_for_clusters",
    )
    centroid = VectorField(dimensions=512, null=True, blank=True)
    centroid_count = models.PositiveIntegerField(default=0)
    created_at = models.DateTimeField(auto_now_add=True, db_index=True)

    class Meta:
        ordering = ["-created_at", "-id"]
        indexes = [
            HnswIndex(
                name="cluster_centroid_hnsw_idx",
                fields=["centroid"],
                m=16,
                ef_construction=64,
                opclasses=["vector_cosine_ops"],
            ),
        ]

    def __str__(self) -> str:
        return self.name or f"Person {str(self.id)[:8]}"


class Face(models.Model):
    """Represents a detected face bounding box and embedding vector within a Photo."""

    id = models.UUIDField(primary_key=True, default=uuid.uuid4, editable=False)
    photo = models.ForeignKey(
        "gallery.Photo",
        on_delete=models.CASCADE,
        related_name="faces",
    )
    cluster = models.ForeignKey(
        PersonCluster,
        on_delete=models.SET_NULL,
        null=True,
        blank=True,
        related_name="faces",
    )
    bbox = models.JSONField(default=dict)
    embedding = VectorField(dimensions=512, null=True, blank=True)
    confidence = models.FloatField(default=0.0)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ["-confidence", "-created_at"]
        indexes = [
            HnswIndex(
                name="face_embedding_hnsw_idx",
                fields=["embedding"],
                m=16,
                ef_construction=64,
                opclasses=["vector_cosine_ops"],
            ),
        ]

    def __str__(self) -> str:
        return f"Face {str(self.id)[:8]} on {self.photo_id}"


class PhotoVLMCache(models.Model):
    """
    Versioned lazy VLM caption & VQA cache per photo.
    Populated on demand (write-back) or during optional idle backfill so
    photo uploads never block on VLM inference.
    """

    photo = models.OneToOneField(
        "gallery.Photo",
        primary_key=True,
        on_delete=models.CASCADE,
        related_name="vlm_cache",
    )
    model_name = models.CharField(max_length=128)
    model_version = models.CharField(max_length=64, db_index=True)
    caption = models.TextField(blank=True, default="")
    caption_embedding = VectorField(dimensions=768, null=True, blank=True)
    raw_answers = models.JSONField(default=dict, blank=True)
    processed_at = models.DateTimeField(auto_now=True, db_index=True)

    class Meta:
        db_table = "photo_vlm_cache"
        indexes = [
            GinIndex(
                fields=["caption"],
                name="vlm_cache_caption_trgm_idx",
                opclasses=["gin_trgm_ops"],
            ),
            GinIndex(
                SearchVector("caption", config="simple"),
                name="vlm_cache_caption_tsv_idx",
            ),
            HnswIndex(
                name="vlm_cache_emb_hnsw_idx",
                fields=["caption_embedding"],
                m=16,
                ef_construction=64,
                opclasses=["vector_cosine_ops"],
            ),
        ]

    def __str__(self) -> str:
        return f"VLM Cache ({self.model_name}:{self.model_version}) for {self.photo_id}"
