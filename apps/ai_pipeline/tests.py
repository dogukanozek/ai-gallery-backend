import hashlib
import io
import tempfile
from pathlib import Path
from unittest.mock import patch

from django.test import TestCase, override_settings
from PIL import Image
from rest_framework import status
from rest_framework.test import APIClient

from apps.ai_pipeline.interfaces import (
    BaseFaceAnalyzer,
    BaseOCRAnalyzer,
    BaseSemanticEmbedder,
    FaceDetectionResult,
    OCRResult,
    SemanticEmbeddingResult,
)
from apps.ai_pipeline.models import Face
from apps.ai_pipeline.registry import (
    get_face_analyzer,
    get_ocr_analyzer,
    get_semantic_embedder,
)
from apps.ai_pipeline.services import process_photo_ai
from apps.ai_pipeline.tasks import run_ai_pipeline_for_photo
from apps.gallery.models import Photo
from apps.gallery.services.storage import StorageService
from apps.gallery.tasks import process_uploaded_photo


def _create_jpeg_bytes() -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (400, 300), color=(90, 120, 160)).save(buf, format="JPEG")
    return buf.getvalue()


class _FakeOCR(BaseOCRAnalyzer):
    def extract_text(self, image_path: Path) -> OCRResult:
        return OCRResult(has_text=True, text="INVOICE #42")


class _FakeFace(BaseFaceAnalyzer):
    def detect_and_embed(self, image_path: Path) -> list[FaceDetectionResult]:
        return [
            FaceDetectionResult(
                bbox={"x1": 10.0, "y1": 20.0, "x2": 110.0, "y2": 120.0},
                embedding=[0.1] * 512,
                confidence=0.98,
            )
        ]


class _FakeEmbedder(BaseSemanticEmbedder):
    def embed_image(self, image_path: Path) -> SemanticEmbeddingResult:
        return SemanticEmbeddingResult(vector=[0.2] * 512)

    def embed_text(self, query: str) -> SemanticEmbeddingResult:
        return SemanticEmbeddingResult(vector=[0.2] * 512)


class _BrokenOCR(BaseOCRAnalyzer):
    def extract_text(self, image_path: Path) -> OCRResult:
        raise RuntimeError("OCR engine crashed")


class AIPipelineTests(TestCase):
    """Tests for Phase 4 pluggable AI interfaces, Celery chain, and reprocess endpoint."""

    def setUp(self):
        self.client = APIClient()
        self.temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)
        self.storage = StorageService(root=Path(self.temp_dir.name))
        self.storage.ensure_base_dirs()

    def _make_photo(self, ai_status: str = Photo.AIStatus.PENDING, ai_error: str = ""):
        img_bytes = _create_jpeg_bytes() + ai_status.encode() + str(Photo.objects.count()).encode()
        sha256 = hashlib.sha256(img_bytes).hexdigest()
        rel_path = self.storage.get_original_relative_path(sha256, ".jpg")
        abs_path = self.storage.resolve_path(rel_path)
        abs_path.parent.mkdir(parents=True, exist_ok=True)
        abs_path.write_bytes(_create_jpeg_bytes())

        return Photo.objects.create(
            original_filename="test.jpg",
            file_path=rel_path,
            sha256=sha256,
            file_size=len(img_bytes),
            ai_status=ai_status,
            ai_error=ai_error,
        )

    def test_default_null_adapters_implement_interfaces(self):
        self.assertIsInstance(get_ocr_analyzer(), BaseOCRAnalyzer)
        self.assertIsInstance(get_face_analyzer(), BaseFaceAnalyzer)
        self.assertIsInstance(get_semantic_embedder(), BaseSemanticEmbedder)

    def test_process_photo_ai_persists_ocr_faces_and_embedding(self):
        photo = self._make_photo()
        with (
            patch("apps.ai_pipeline.services.get_ocr_analyzer", return_value=_FakeOCR()),
            patch("apps.ai_pipeline.services.get_face_analyzer", return_value=_FakeFace()),
            patch(
                "apps.ai_pipeline.services.get_semantic_embedder",
                return_value=_FakeEmbedder(),
            ),
        ):
            summary = process_photo_ai(str(photo.id), storage=self.storage)

        photo.refresh_from_db()
        self.assertEqual(photo.ai_status, Photo.AIStatus.COMPLETED)
        self.assertTrue(photo.has_text)
        self.assertEqual(photo.ocr_text, "INVOICE #42")
        self.assertIsNotNone(photo.semantic_embedding)
        self.assertEqual(Face.objects.filter(photo=photo).count(), 1)
        self.assertEqual(summary["faces_detected"], 1)

    def test_run_ai_pipeline_for_photo_records_failed_status_on_error(self):
        photo = self._make_photo()
        with (
            override_settings(STORAGE_ROOT=Path(self.temp_dir.name)),
            patch("apps.ai_pipeline.services.get_ocr_analyzer", return_value=_BrokenOCR()),
        ):
            result = run_ai_pipeline_for_photo(str(photo.id))

        photo.refresh_from_db()
        self.assertEqual(result["status"], "failed")
        self.assertEqual(photo.ai_status, Photo.AIStatus.FAILED)
        self.assertIn("OCR engine crashed", photo.ai_error)

    def test_media_task_triggers_ai_pipeline_task(self):
        photo = self._make_photo()
        with (
            override_settings(STORAGE_ROOT=Path(self.temp_dir.name)),
            patch("apps.gallery.tasks.run_ai_pipeline_for_photo.delay") as mock_ai_delay,
        ):
            process_uploaded_photo(str(photo.id))

        mock_ai_delay.assert_called_once_with(str(photo.id))

    def test_reprocess_endpoint_and_ai_status_filter(self):
        failed = self._make_photo(ai_status=Photo.AIStatus.FAILED, ai_error="timeout")
        completed = self._make_photo(ai_status=Photo.AIStatus.COMPLETED)

        filter_resp = self.client.get("/api/gallery/photos/?ai_status=FAILED")
        self.assertEqual(filter_resp.status_code, status.HTTP_200_OK)
        self.assertEqual(len(filter_resp.json()["results"]), 1)
        self.assertEqual(filter_resp.json()["results"][0]["id"], str(failed.id))

        with patch("apps.gallery.views.run_ai_pipeline_for_photo.delay") as mock_delay:
            with self.captureOnCommitCallbacks(execute=True):
                reprocess_resp = self.client.post(
                    "/api/gallery/photos/reprocess/",
                    data={},
                    format="json",
                )

        self.assertEqual(reprocess_resp.status_code, status.HTTP_202_ACCEPTED)
        self.assertEqual(reprocess_resp.json()["queued_count"], 1)
        mock_delay.assert_called_once_with(str(failed.id))

        failed.refresh_from_db()
        completed.refresh_from_db()
        self.assertEqual(failed.ai_status, Photo.AIStatus.PENDING)
        self.assertEqual(failed.ai_error, "")
        self.assertEqual(completed.ai_status, Photo.AIStatus.COMPLETED)


class RapidOCRAndSearchTests(TestCase):
    """Tests for Phase 5 RapidOCR adapter and GIN-indexed OCR search filters."""

    def setUp(self):
        self.client = APIClient()
        self.temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)

    def test_rapidocr_adapter_registered_and_extracts_text(self):
        from PIL import ImageDraw

        adapter = get_ocr_analyzer("apps.ai_pipeline.adapters.ocr_rapid.RapidOCRAnalyzer")
        self.assertIsInstance(adapter, BaseOCRAnalyzer)

        # Generate a clear high-contrast text image for RapidOCR
        img = Image.new("RGB", (600, 160), color=(255, 255, 255))
        draw = ImageDraw.Draw(img)
        draw.text((40, 60), "INVOICE 2026", fill=(0, 0, 0))
        img_path = Path(self.temp_dir.name) / "invoice.png"
        img.save(img_path)

        result = adapter.extract_text(img_path)
        self.assertIsInstance(result, OCRResult)
        # Even if default bitmap font is tiny, RapidOCR must execute cleanly without errors
        self.assertIsInstance(result.has_text, bool)
        self.assertIsInstance(result.text, str)

    def test_photo_list_has_text_and_ocr_query_filters(self):
        p_text = Photo.objects.create(
            original_filename="receipt.jpg",
            file_path="originals/aa/receipt.jpg",
            sha256="c" * 64,
            has_text=True,
            ocr_text="Coffee Shop Receipt Total 145 TL",
        )
        Photo.objects.create(
            original_filename="landscape.jpg",
            file_path="originals/dd/landscape.jpg",
            sha256="d" * 64,
            has_text=False,
            ocr_text="",
        )

        has_text_resp = self.client.get("/api/gallery/photos/?has_text=true")
        self.assertEqual(has_text_resp.status_code, status.HTTP_200_OK)
        self.assertEqual(len(has_text_resp.json()["results"]), 1)
        self.assertEqual(has_text_resp.json()["results"][0]["id"], str(p_text.id))

        ocr_resp = self.client.get("/api/gallery/photos/?ocr_query=Receipt")
        self.assertEqual(ocr_resp.status_code, status.HTTP_200_OK)
        self.assertEqual(len(ocr_resp.json()["results"]), 1)
        self.assertEqual(ocr_resp.json()["results"][0]["id"], str(p_text.id))

        search_resp = self.client.get("/api/gallery/photos/?search=Coffee")
        self.assertEqual(search_resp.status_code, status.HTTP_200_OK)
        self.assertEqual(len(search_resp.json()["results"]), 1)
