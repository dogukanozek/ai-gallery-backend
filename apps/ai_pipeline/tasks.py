import logging

import redis
from celery import shared_task
from django.conf import settings
from django.db import transaction

from apps.ai_pipeline.clustering import assign_unclustered_faces
from apps.ai_pipeline.services import (
    process_photo_ai,
    process_photo_faces_and_semantic,
    process_photo_ocr,
)
from apps.gallery.models import Photo

logger = logging.getLogger(__name__)


@shared_task(name="ai_pipeline.ping")
def ping_worker() -> str:
    """Simple task to verify Celery worker responsiveness."""
    return "pong"


@shared_task(name="ai_pipeline.cluster_faces")
def cluster_faces_task() -> dict[str, int]:
    """Group newly detected unclustered faces into PersonCluster records."""
    try:
        client = redis.from_url(settings.CELERY_BROKER_URL, socket_connect_timeout=2)
        lock = client.lock("ai_pipeline:cluster_faces_lock", timeout=120, blocking_timeout=0)
        if not lock.acquire(blocking=False):
            return {"total_processed": 0, "assigned_existing": 0, "created_clusters": 0, "skipped": 1}
        try:
            return assign_unclustered_faces()
        finally:
            try:
                lock.release()
            except Exception:
                pass
    except Exception:
        return assign_unclustered_faces()


def _schedule_debounced_clustering() -> None:
    """
    Queue face clustering at most once per cooldown window during bulk imports
    so individual photos do not flood the ai_faces queue with duplicate jobs.
    """
    try:
        client = redis.from_url(settings.CELERY_BROKER_URL, socket_connect_timeout=1)
        if client.set("ai_pipeline:cluster_faces_scheduled", "1", nx=True, ex=15):
            cluster_faces_task.apply_async(countdown=10)
    except Exception:
        cluster_faces_task.delay()


@shared_task(name="ai_pipeline.run_faces_for_photo", bind=True, max_retries=1)
def run_faces_for_photo(self, photo_id: str) -> dict:
    """Run fast face detection (+ optional semantic embedding) on the ai_faces queue."""
    Photo.objects.filter(id=photo_id).update(
        face_status=Photo.AIStatus.PROCESSING,
        ai_status=Photo.AIStatus.PROCESSING,
    )
    try:
        result = process_photo_faces_and_semantic(photo_id)
    except Photo.DoesNotExist:
        logger.warning("Photo %s disappeared before face analysis.", photo_id)
        return {"photo_id": photo_id, "status": "missing"}
    except Exception as exc:
        logger.exception("Face analysis failed for photo %s: %s", photo_id, exc)
        with transaction.atomic():
            Photo.objects.filter(id=photo_id).update(
                face_status=Photo.AIStatus.FAILED,
                ai_status=Photo.AIStatus.FAILED,
                ai_error=str(exc),
            )
        return {"photo_id": photo_id, "status": "failed", "error": str(exc)}

    if result.get("faces_detected", 0) > 0:
        _schedule_debounced_clustering()

    return result


@shared_task(name="ai_pipeline.run_ocr_for_photo", bind=True, max_retries=1)
def run_ocr_for_photo(self, photo_id: str) -> dict:
    """Run OCR text extraction independently on the ai_ocr queue."""
    Photo.objects.filter(id=photo_id).update(
        ocr_status=Photo.AIStatus.PROCESSING,
    )
    try:
        return process_photo_ocr(photo_id)
    except Photo.DoesNotExist:
        logger.warning("Photo %s disappeared before OCR analysis.", photo_id)
        return {"photo_id": photo_id, "status": "missing"}
    except Exception as exc:
        logger.exception("OCR analysis failed for photo %s: %s", photo_id, exc)
        Photo.objects.filter(id=photo_id).update(
            ocr_status=Photo.AIStatus.FAILED,
            ai_status=Photo.AIStatus.FAILED,
            ai_error=str(exc),
        )
        return {"photo_id": photo_id, "status": "failed", "error": str(exc)}


@shared_task(name="ai_pipeline.backfill_semantic_for_photo", bind=True, max_retries=1)
def backfill_semantic_for_photo(self, photo_id: str) -> dict:
    """Compute only semantic_embedding for an existing photo without re-running face detection."""
    from apps.ai_pipeline.registry import get_semantic_embedder
    from apps.ai_pipeline.services import _resolve_analysis_image_path
    from apps.gallery.services.storage import StorageService

    if not getattr(settings, "AI_ENABLE_SEMANTIC", True):
        return {"photo_id": photo_id, "status": "disabled"}

    try:
        photo = Photo.objects.get(id=photo_id)
    except Photo.DoesNotExist:
        logger.warning("Photo %s disappeared before semantic backfill.", photo_id)
        return {"photo_id": photo_id, "status": "missing"}

    if photo.semantic_embedding is not None:
        return {"photo_id": photo_id, "status": "already_indexed"}

    storage = StorageService()
    image_path = _resolve_analysis_image_path(photo, storage)
    if not image_path.exists():
        logger.warning("Image not found for semantic backfill of photo %s: %s", photo_id, image_path)
        return {"photo_id": photo_id, "status": "file_missing"}

    try:
        result = get_semantic_embedder().embed_image(image_path)
        if result.vector:
            Photo.objects.filter(id=photo_id).update(semantic_embedding=result.vector)
            return {"photo_id": photo_id, "status": "completed", "has_embedding": True}
        return {"photo_id": photo_id, "status": "empty_vector", "has_embedding": False}
    except Exception as exc:
        logger.exception("Semantic backfill failed for photo %s: %s", photo_id, exc)
        return {"photo_id": photo_id, "status": "failed", "error": str(exc)}


@shared_task(name="ai_pipeline.run_for_photo", bind=True, max_retries=1)
def run_ai_pipeline_for_photo(self, photo_id: str) -> dict:
    """
    Run all enabled pluggable AI analyzers (OCR, face detection, semantic embedding)
    for a photo in a single task.
    """
    Photo.objects.filter(id=photo_id).update(
        face_status=Photo.AIStatus.PROCESSING,
        ocr_status=Photo.AIStatus.PROCESSING,
        ai_status=Photo.AIStatus.PROCESSING,
        ai_error="",
    )
    try:
        result = process_photo_ai(photo_id)
    except Photo.DoesNotExist:
        logger.warning("Photo %s disappeared before AI pipeline execution.", photo_id)
        return {"photo_id": photo_id, "status": "missing"}
    except Exception as exc:
        logger.exception("AI pipeline failed for photo %s: %s", photo_id, exc)
        Photo.objects.filter(id=photo_id).update(
            face_status=Photo.AIStatus.FAILED,
            ocr_status=Photo.AIStatus.FAILED,
            ai_status=Photo.AIStatus.FAILED,
            ai_error=str(exc),
        )
        return {"photo_id": photo_id, "status": "failed", "error": str(exc)}

    if result.get("faces_detected", 0) > 0:
        cluster_faces_task.delay()

    return result


@shared_task(name="ai_pipeline.run_vlm_on_demand", bind=True, max_retries=0)
def run_vlm_on_demand(
    self,
    session_id: str,
    query: str,
    shortlist_ids: list[str],
    all_candidate_ids: list[str],
    intent: str = "SEMANTIC_HYBRID",
) -> dict:
    """
    Stage 5 (vlm_on_demand queue, concurrency=1): run VLM verification and lazy
    caption write-back on at most VLM_MAX_CANDIDATES shortlist photos, then update
    the Redis search session with reranked photo IDs and VLM explanations.
    """
    from apps.ai_pipeline.models import PhotoVLMCache
    from apps.ai_pipeline.registry import get_caption_analyzer, get_semantic_embedder
    from apps.ai_pipeline.search import query_cache_hash, update_vlm_search_session
    from apps.ai_pipeline.services import _resolve_analysis_image_path
    from apps.gallery.services.storage import StorageService

    max_candidates = int(getattr(settings, "VLM_MAX_CANDIDATES", 8))
    target_ids = list(shortlist_ids[:max_candidates])
    q_hash = query_cache_hash(query)

    try:
        adapter = get_caption_analyzer()
        model_name = getattr(adapter, "model_name", adapter.__class__.__name__)
        model_version = getattr(adapter, "model_version", "v1")
        storage = StorageService()

        photos_by_id = {
            str(p.id): p
            for p in Photo.objects.filter(id__in=target_ids).only(
                "id", "thumb_1080_path", "file_path", "ai_caption"
            )
        }
        caches_by_id = {
            str(c.photo_id): c
            for c in PhotoVLMCache.objects.filter(photo_id__in=target_ids)
        }

        vlm_details: dict[str, dict] = {}
        scored_shortlist: list[tuple[int, float, int, str]] = []

        for orig_idx, pid in enumerate(target_ids):
            photo = photos_by_id.get(pid)
            if photo is None:
                continue

            cache_obj = caches_by_id.get(pid)
            is_fresh_version = (
                cache_obj is not None
                and cache_obj.model_version == model_version
                and cache_obj.model_name == model_name
            )
            cached_vqa = (
                (cache_obj.raw_answers or {}).get(q_hash)
                if is_fresh_version
                else None
            )

            if cached_vqa is not None:
                matches = bool(cached_vqa.get("matches", False))
                answer = str(cached_vqa.get("answer", ""))
                confidence = float(cached_vqa.get("confidence", 0.5))
                caption = cache_obj.caption if cache_obj else photo.ai_caption
            else:
                image_path = _resolve_analysis_image_path(photo, storage)
                if not image_path.exists():
                    continue

                vqa = adapter.verify_query(image_path, query)
                matches = vqa.matches
                answer = vqa.answer
                confidence = vqa.confidence

                caption = (
                    cache_obj.caption
                    if (is_fresh_version and cache_obj and cache_obj.caption)
                    else (photo.ai_caption or vqa.caption)
                )
                if not caption:
                    caption = adapter.describe(image_path).caption

                # Lazy write-back to PhotoVLMCache (+ caption_embedding if missing)
                cap_embedding = (
                    cache_obj.caption_embedding
                    if (cache_obj is not None and cache_obj.caption_embedding is not None)
                    else None
                )
                if caption and cap_embedding is None and getattr(settings, "AI_ENABLE_SEMANTIC", False):
                    try:
                        emb_res = get_semantic_embedder().embed_text(caption)
                        if emb_res.vector:
                            cap_embedding = emb_res.vector
                    except Exception:
                        pass

                answers_map = dict(cache_obj.raw_answers or {}) if is_fresh_version and cache_obj else {}
                answers_map[q_hash] = {
                    "query": query,
                    "matches": matches,
                    "answer": answer,
                    "confidence": confidence,
                }
                PhotoVLMCache.objects.update_or_create(
                    photo_id=photo.id,
                    defaults={
                        "model_name": model_name,
                        "model_version": model_version,
                        "caption": caption,
                        "caption_embedding": cap_embedding,
                        "raw_answers": answers_map,
                    },
                )
                if caption and caption != photo.ai_caption:
                    Photo.objects.filter(id=photo.id).update(ai_caption=caption)

            vlm_details[pid] = {
                "matches": matches,
                "answer": answer,
                "confidence": round(confidence, 4),
                "caption": caption,
            }
            scored_shortlist.append((1 if matches else 0, confidence, -orig_idx, pid))

        scored_shortlist.sort(reverse=True)
        reranked_shortlist = [pid for _, _, _, pid in scored_shortlist]
        shortlist_set = set(reranked_shortlist)
        tail_ids = [pid for pid in all_candidate_ids if pid not in shortlist_set]
        final_ids = reranked_shortlist + tail_ids

        matched_answers = [
            vlm_details[pid]["answer"]
            for pid in reranked_shortlist
            if vlm_details.get(pid, {}).get("matches") and vlm_details[pid].get("answer")
        ]
        summary_answer = matched_answers[0] if matched_answers else None

        update_vlm_search_session(
            session_id,
            {
                "status": "completed",
                "photo_ids": final_ids,
                "summary_answer": summary_answer,
                "vlm_details": vlm_details,
                "vlm_used": True,
                "matched_count": len(matched_answers),
            },
        )
        return {
            "session_id": session_id,
            "status": "completed",
            "processed": len(vlm_details),
            "matched": len(matched_answers),
        }
    except Exception as exc:
        logger.exception("On-demand VLM verification failed for session %s: %s", session_id, exc)
        update_vlm_search_session(
            session_id,
            {
                "status": "failed",
                "error": str(exc),
                "vlm_used": False,
            },
        )
        return {"session_id": session_id, "status": "failed", "error": str(exc)}
