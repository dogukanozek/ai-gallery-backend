from typing import Any

from django.conf import settings
from django.db import transaction

from apps.ai_pipeline.models import Face
from apps.ai_pipeline.registry import (
    get_face_analyzer,
    get_ocr_analyzer,
    get_semantic_embedder,
)
from apps.gallery.models import Photo
from apps.gallery.services.storage import StorageService


def _resolve_analysis_image_path(photo: Photo, storage: StorageService):
    """Prefer the 1080px WebP preview for AI inference, falling back to original."""
    if photo.thumb_1080_path:
        thumb_path = storage.resolve_path(photo.thumb_1080_path)
        if thumb_path.exists():
            return thumb_path
    return storage.resolve_path(photo.file_path)


def process_photo_ai(
    photo_id: str,
    storage: StorageService | None = None,
) -> dict[str, Any]:
    """
    Execute the pluggable AI pipeline (OCR, face detection, semantic embedding)
    for a single Photo using registered abstract interfaces.
    """
    storage = storage or StorageService()
    photo = Photo.objects.get(id=photo_id)
    image_path = _resolve_analysis_image_path(photo, storage)

    if not image_path.exists():
        raise FileNotFoundError(f"Source image not found for photo {photo_id}")

    ocr_result = (
        get_ocr_analyzer().extract_text(image_path)
        if getattr(settings, "AI_ENABLE_OCR", True)
        else None
    )
    face_results = (
        get_face_analyzer().detect_and_embed(image_path)
        if getattr(settings, "AI_ENABLE_FACES", True)
        else []
    )
    embedding_result = (
        get_semantic_embedder().embed_image(image_path)
        if getattr(settings, "AI_ENABLE_SEMANTIC", True)
        else None
    )

    with transaction.atomic():
        if ocr_result is not None:
            photo.has_text = bool(ocr_result.has_text)
            photo.ocr_text = ocr_result.text or ""
        if embedding_result is not None and embedding_result.vector:
            photo.semantic_embedding = embedding_result.vector

        photo.ai_status = Photo.AIStatus.COMPLETED
        photo.ai_error = ""
        photo.save(
            update_fields=[
                "has_text",
                "ocr_text",
                "semantic_embedding",
                "ai_status",
                "ai_error",
            ]
        )

        # Replace previously extracted faces for idempotent reprocessing
        if getattr(settings, "AI_ENABLE_FACES", True):
            Face.objects.filter(photo=photo).delete()
            if face_results:
                Face.objects.bulk_create(
                    [
                        Face(
                            photo=photo,
                            bbox=item.bbox,
                            embedding=item.embedding or None,
                            confidence=item.confidence,
                        )
                        for item in face_results
                    ]
                )

    return {
        "photo_id": str(photo.id),
        "has_text": photo.has_text,
        "faces_detected": len(face_results),
        "has_embedding": bool(embedding_result and embedding_result.vector),
    }
