from django.conf import settings
from rest_framework import serializers

from apps.ai_pipeline.models import PersonCluster
from apps.gallery.models import Album, Photo


class CheckHashesSerializer(serializers.Serializer):
    """Validates a batch of SHA-256 hashes for pre-upload deduplication."""

    hashes = serializers.ListField(
        child=serializers.RegexField(
            regex=r"^[a-fA-F0-9]{64}$",
            error_messages={
                "invalid": "Each hash must be a 64-character hex SHA-256 string."
            },
        ),
        allow_empty=True,
        max_length=settings.HASH_CHECK_MAX_BATCH,
    )

    def validate_hashes(self, value: list[str]) -> list[str]:
        seen = set()
        normalized = []
        for item in value:
            lowered = item.lower()
            if lowered not in seen:
                seen.add(lowered)
                normalized.append(lowered)
        return normalized


class PhotoSerializer(serializers.ModelSerializer):
    """Serializes a Photo with relative media URLs and display date."""

    display_date = serializers.SerializerMethodField()
    thumb_300_url = serializers.SerializerMethodField()
    thumb_1080_url = serializers.SerializerMethodField()
    original_url = serializers.SerializerMethodField()
    download_url = serializers.SerializerMethodField()
    similarity = serializers.SerializerMethodField()
    has_semantic = serializers.SerializerMethodField()
    semantic_preview = serializers.SerializerMethodField()

    class Meta:
        model = Photo
        fields = [
            "id",
            "source_type",
            "original_filename",
            "relative_source_path",
            "sha256",
            "file_size",
            "width",
            "height",
            "blurhash",
            "taken_at",
            "display_date",
            "exif_data",
            "is_favorite",
            "has_text",
            "ocr_text",
            "ai_caption",
            "has_semantic",
            "semantic_preview",
            "media_status",
            "ai_status",
            "ai_error",
            "created_at",
            "thumb_300_url",
            "thumb_1080_url",
            "original_url",
            "download_url",
            "similarity",
        ]
        read_only_fields = fields

    def get_has_semantic(self, obj: Photo) -> bool:
        annotated = getattr(obj, "has_semantic_ann", None)
        if annotated is not None:
            return bool(annotated)
        return obj.semantic_embedding is not None

    def get_semantic_preview(self, obj: Photo) -> str | None:
        if "semantic_embedding" in obj.get_deferred_fields():
            return None
        vec = obj.semantic_embedding
        if vec is None:
            return None
        head = ", ".join(f"{float(v):.4f}" for v in vec[:6])
        return f"{len(vec)}-d [{head}, ...]"

    def get_similarity(self, obj: Photo) -> float | None:
        dist = getattr(obj, "semantic_distance", None)
        if dist is None:
            return None
        return round(min(1.0, max(0.0, 1.0 - float(dist))), 4)

    def get_display_date(self, obj: Photo) -> str:
        dt = obj.taken_at or obj.created_at
        return dt.isoformat() if dt else ""

    def get_thumb_300_url(self, obj: Photo) -> str:
        return f"/api/gallery/photos/{obj.id}/thumb/300/"

    def get_thumb_1080_url(self, obj: Photo) -> str:
        return f"/api/gallery/photos/{obj.id}/thumb/1080/"

    def get_original_url(self, obj: Photo) -> str:
        return f"/api/gallery/photos/{obj.id}/original/"

    def get_download_url(self, obj: Photo) -> str:
        return f"/api/gallery/photos/{obj.id}/original/?download=1"


class PhotoUpdateSerializer(serializers.ModelSerializer):
    """Allows updating mutable photo attributes such as favorite status."""

    class Meta:
        model = Photo
        fields = ["is_favorite"]


class BulkPhotoIdsSerializer(serializers.Serializer):
    """Validates a non-empty list of photo UUIDs for bulk operations."""

    photo_ids = serializers.ListField(
        child=serializers.UUIDField(),
        allow_empty=False,
        max_length=500,
    )


class BulkFavoriteSerializer(BulkPhotoIdsSerializer):
    """Validates bulk favorite toggle payload."""

    is_favorite = serializers.BooleanField()


class AlbumSerializer(serializers.ModelSerializer):
    """Serializes an Album with photo count and cover thumbnail URL."""

    photo_count = serializers.IntegerField(read_only=True, default=0)
    cover_thumb_300_url = serializers.SerializerMethodField()

    class Meta:
        model = Album
        fields = [
            "id",
            "title",
            "cover_photo",
            "cover_thumb_300_url",
            "photo_count",
            "created_at",
        ]
        read_only_fields = ["id", "cover_thumb_300_url", "photo_count", "created_at"]

    def get_cover_thumb_300_url(self, obj: Album) -> str | None:
        if obj.cover_photo_id:
            return f"/api/gallery/photos/{obj.cover_photo_id}/thumb/300/"
        return None


class AlbumCreateSerializer(serializers.ModelSerializer):
    """Validates album creation with optional initial photo IDs."""

    photo_ids = serializers.ListField(
        child=serializers.UUIDField(),
        required=False,
        allow_empty=True,
        max_length=500,
        write_only=True,
    )

    class Meta:
        model = Album
        fields = ["id", "title", "cover_photo", "photo_ids"]
        read_only_fields = ["id"]

    def create(self, validated_data):
        from django.db import transaction

        photo_ids = validated_data.pop("photo_ids", [])
        with transaction.atomic():
            album = Album.objects.create(**validated_data)
            if photo_ids:
                photos = list(Photo.objects.filter(id__in=photo_ids).only("id"))
                album.photos.add(*photos)
                if album.cover_photo_id is None and photos:
                    album.cover_photo = photos[0]
                    album.save(update_fields=["cover_photo"])
        return album


class AlbumPhotosActionSerializer(BulkPhotoIdsSerializer):
    """Validates adding or removing photos from an album."""

    action = serializers.ChoiceField(choices=["add", "remove"], default="add")


class PhotoReprocessSerializer(serializers.Serializer):
    """Validates requests to re-queue photos through the AI pipeline."""

    photo_ids = serializers.ListField(
        child=serializers.UUIDField(),
        required=False,
        allow_empty=True,
        max_length=500,
    )
    statuses = serializers.ListField(
        child=serializers.ChoiceField(choices=Photo.AIStatus.values),
        required=False,
        allow_empty=False,
    )
    all = serializers.BooleanField(required=False, default=False)


class PersonClusterSerializer(serializers.ModelSerializer):
    """Serializes a PersonCluster with face crop URL and photo count."""

    photo_count = serializers.IntegerField(read_only=True, default=0)
    face_count = serializers.IntegerField(read_only=True, default=0)
    cover_face_url = serializers.SerializerMethodField()

    class Meta:
        model = PersonCluster
        fields = [
            "id",
            "name",
            "cover_face",
            "cover_face_url",
            "photo_count",
            "face_count",
            "created_at",
        ]
        read_only_fields = [
            "id",
            "cover_face_url",
            "photo_count",
            "face_count",
            "created_at",
        ]

    def validate_name(self, value: str | None) -> str | None:
        if value is None:
            return None
        return value.strip()

    def validate_cover_face(self, value):
        if value is not None and self.instance is not None and value.cluster_id != self.instance.id:
            raise serializers.ValidationError("cover_face must belong to this PersonCluster.")
        return value

    def get_cover_face_url(self, obj: PersonCluster) -> str | None:
        if obj.cover_face_id:
            return f"/api/gallery/faces/{obj.cover_face_id}/crop/"
        return None


class PersonClusterReclusterSerializer(serializers.Serializer):
    """Validates face reclustering parameters."""

    threshold = serializers.FloatField(required=False, min_value=0.2, max_value=0.9)
    reset_all = serializers.BooleanField(required=False, default=False)


class PersonClusterMergeSerializer(serializers.Serializer):
    """Validates merging one or more PersonClusters into a target cluster."""

    target_cluster_id = serializers.UUIDField()
    source_cluster_ids = serializers.ListField(
        child=serializers.UUIDField(),
        allow_empty=False,
        max_length=100,
    )


class PersonClusterBulkDeleteSerializer(serializers.Serializer):
    """Validates a non-empty list of person cluster UUIDs for bulk removal."""

    cluster_ids = serializers.ListField(
        child=serializers.UUIDField(),
        allow_empty=False,
        max_length=200,
    )
