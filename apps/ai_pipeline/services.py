from typing import Any

from django.conf import settings
from django.db import transaction

from apps.ai_pipeline.models import Face
from apps.ai_pipeline.registry import (
    get_caption_analyzer,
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


def _face_group_enabled() -> bool:
    return bool(
        getattr(settings, "AI_ENABLE_FACES", True)
        or getattr(settings, "AI_ENABLE_SEMANTIC", True)
        or getattr(settings, "AI_ENABLE_CAPTION", False)
    )


def _sync_aggregate_ai_status(photo: Photo) -> None:
    """Compute overall ai_status from enabled face/semantic/caption and OCR stages."""
    face_group_enabled = _face_group_enabled()
    ocr_enabled = bool(getattr(settings, "AI_ENABLE_OCR", True))

    face_failed = face_group_enabled and photo.face_status == Photo.AIStatus.FAILED
    ocr_failed = ocr_enabled and photo.ocr_status == Photo.AIStatus.FAILED

    face_done = (not face_group_enabled) or photo.face_status == Photo.AIStatus.COMPLETED
    ocr_done = (not ocr_enabled) or photo.ocr_status == Photo.AIStatus.COMPLETED

    if face_failed or ocr_failed:
        photo.ai_status = Photo.AIStatus.FAILED
    elif face_done and ocr_done:
        photo.ai_status = Photo.AIStatus.COMPLETED
    else:
        photo.ai_status = Photo.AIStatus.PROCESSING


def process_photo_ocr(
    photo_id: str,
    storage: StorageService | None = None,
) -> dict[str, Any]:
    """Run only the OCR stage for a Photo."""
    storage = storage or StorageService()
    photo = Photo.objects.only("id", "thumb_1080_path", "file_path").get(id=photo_id)
    image_path = _resolve_analysis_image_path(photo, storage)
    if not image_path.exists():
        raise FileNotFoundError(f"Source image not found for photo {photo_id}")

    ocr_result = (
        get_ocr_analyzer().extract_text(image_path)
        if getattr(settings, "AI_ENABLE_OCR", True)
        else None
    )

    with transaction.atomic():
        locked = Photo.objects.select_for_update().get(id=photo_id)
        if ocr_result is not None:
            locked.has_text = bool(ocr_result.has_text)
            locked.ocr_text = ocr_result.text or ""
        locked.ocr_status = Photo.AIStatus.COMPLETED
        _sync_aggregate_ai_status(locked)
        if locked.ai_status == Photo.AIStatus.COMPLETED:
            locked.ai_error = ""
        locked.save(
            update_fields=[
                "has_text",
                "ocr_text",
                "ocr_status",
                "ai_status",
                "ai_error",
            ]
        )

    return {
        "photo_id": str(photo.id),
        "has_text": bool(ocr_result and ocr_result.has_text),
    }


def _bbox_iou(a: dict[str, Any], b: dict[str, Any]) -> float:
    ax1, ay1, ax2, ay2 = (
        float(a.get("x1", 0)),
        float(a.get("y1", 0)),
        float(a.get("x2", 0)),
        float(a.get("y2", 0)),
    )
    bx1, by1, bx2, by2 = (
        float(b.get("x1", 0)),
        float(b.get("y1", 0)),
        float(b.get("x2", 0)),
        float(b.get("y2", 0)),
    )
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return inter / union if union > 0.0 else 0.0


def _reconcile_photo_faces(locked: Photo, face_results: list[Any]) -> None:
    """
    Update Face rows for a photo while preserving existing cluster assignments
    and PersonCluster.cover_face references when re-processing.
    """
    existing_faces = list(Face.objects.filter(photo=locked))
    used_existing_ids: set[Any] = set()
    to_update: list[Face] = []
    to_create: list[Face] = []

    for item in face_results:
        best_match = None
        best_iou = 0.35
        for ef in existing_faces:
            if ef.id in used_existing_ids:
                continue
            iou = _bbox_iou(ef.bbox or {}, item.bbox or {})
            if iou >= best_iou:
                best_iou = iou
                best_match = ef

        if best_match is not None:
            used_existing_ids.add(best_match.id)
            best_match.bbox = item.bbox
            best_match.embedding = item.embedding or None
            best_match.confidence = item.confidence
            to_update.append(best_match)
        else:
            to_create.append(
                Face(
                    photo=locked,
                    bbox=item.bbox,
                    embedding=item.embedding or None,
                    confidence=item.confidence,
                )
            )

    if to_update:
        Face.objects.bulk_update(to_update, ["bbox", "embedding", "confidence"])
    if to_create:
        Face.objects.bulk_create(to_create)

    stale_ids = [ef.id for ef in existing_faces if ef.id not in used_existing_ids]
    if stale_ids:
        Face.objects.filter(id__in=stale_ids).delete()


def process_photo_faces_and_semantic(
    photo_id: str,
    storage: StorageService | None = None,
) -> dict[str, Any]:
    """Run face detection and optional semantic embedding for a Photo."""
    storage = storage or StorageService()
    photo = Photo.objects.only("id", "thumb_1080_path", "file_path").get(id=photo_id)
    image_path = _resolve_analysis_image_path(photo, storage)
    if not image_path.exists():
        raise FileNotFoundError(f"Source image not found for photo {photo_id}")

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
    caption_result = (
        get_caption_analyzer().describe(image_path)
        if getattr(settings, "AI_ENABLE_CAPTION", False)
        else None
    )

    with transaction.atomic():
        locked = Photo.objects.select_for_update().get(id=photo_id)
        if embedding_result is not None and embedding_result.vector:
            locked.semantic_embedding = embedding_result.vector
        if caption_result is not None and caption_result.caption:
            locked.ai_caption = caption_result.caption
        locked.face_status = Photo.AIStatus.COMPLETED
        _sync_aggregate_ai_status(locked)
        if locked.ai_status == Photo.AIStatus.COMPLETED:
            locked.ai_error = ""
        locked.save(
            update_fields=[
                "semantic_embedding",
                "ai_caption",
                "face_status",
                "ai_status",
                "ai_error",
            ]
        )

        if getattr(settings, "AI_ENABLE_FACES", True):
            _reconcile_photo_faces(locked, face_results)

    return {
        "photo_id": str(photo.id),
        "faces_detected": len(face_results),
        "has_embedding": bool(embedding_result and embedding_result.vector),
    }


def process_photo_ai(
    photo_id: str,
    storage: StorageService | None = None,
) -> dict[str, Any]:
    """
    Execute all enabled AI pipeline stages (OCR, face detection, semantic embedding)
    sequentially for a single Photo.
    """
    ocr_summary = process_photo_ocr(photo_id, storage=storage)
    face_summary = process_photo_faces_and_semantic(photo_id, storage=storage)
    return {
        "photo_id": str(photo_id),
        "has_text": ocr_summary["has_text"],
        "faces_detected": face_summary["faces_detected"],
        "has_embedding": face_summary["has_embedding"],
    }
