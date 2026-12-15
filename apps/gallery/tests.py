import hashlib
import io
import tempfile
from pathlib import Path
from unittest.mock import patch

from django.core.files.uploadedfile import SimpleUploadedFile
from django.test import SimpleTestCase, TestCase, override_settings
from PIL import Image
from rest_framework import status
from rest_framework.test import APIClient

from apps.gallery.models import Photo
from apps.gallery.services.media import process_photo_media
from apps.gallery.services.storage import StorageService


def _create_test_image_bytes(
    size: tuple[int, int] = (1600, 1200),
    image_format: str = "JPEG",
    exif_bytes: bytes | None = None,
) -> bytes:
    buf = io.BytesIO()
    img = Image.new("RGB", size, color=(40, 110, 190))
    save_kwargs = {"format": image_format}
    if exif_bytes:
        save_kwargs["exif"] = exif_bytes
    img.save(buf, **save_kwargs)
    return buf.getvalue()


class HealthCheckTests(SimpleTestCase):
    """Tests for the /api/health/ connectivity probe."""

    def setUp(self):
        self.client = APIClient()

    @patch("apps.gallery.views._check_redis", return_value="ok")
    @patch(
        "apps.gallery.views._check_database",
        return_value={"database": "ok", "pgvector": "available:0.8.0"},
    )
    def test_health_ok(self, mock_db, mock_redis):
        response = self.client.get("/api/health/")
        self.assertEqual(response.status_code, status.HTTP_200_OK)
        data = response.json()
        self.assertEqual(data["status"], "ok")
        self.assertEqual(data["mode"], "single_user_local")
        self.assertEqual(data["services"]["database"], "ok")
        self.assertEqual(data["services"]["redis"], "ok")

    @patch("apps.gallery.views._check_redis", return_value="error")
    @patch(
        "apps.gallery.views._check_database",
        return_value={"database": "ok", "pgvector": "available:0.8.0"},
    )
    def test_health_degraded_when_redis_down(self, mock_db, mock_redis):
        response = self.client.get("/api/health/")
        self.assertEqual(response.status_code, status.HTTP_503_SERVICE_UNAVAILABLE)
        data = response.json()
        self.assertEqual(data["status"], "degraded")
        self.assertEqual(data["services"]["redis"], "error")


class GalleryIngestionTests(TestCase):
    """Tests for check-hashes, upload, and Celery media processing."""

    def setUp(self):
        self.client = APIClient()
        self.temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)

    def test_check_hashes_returns_existing_and_missing(self):
        existing_hash = "a" * 64
        missing_hash = "b" * 64
        Photo.objects.create(
            original_filename="existing.jpg",
            file_path=f"originals/aa/{existing_hash}.jpg",
            sha256=existing_hash,
            file_size=1234,
        )

        response = self.client.post(
            "/api/gallery/check-hashes/",
            data={"hashes": [existing_hash.upper(), missing_hash]},
            format="json",
        )
        self.assertEqual(response.status_code, status.HTTP_200_OK)
        self.assertEqual(response.json()["existing_hashes"], [existing_hash])
        self.assertEqual(response.json()["missing_hashes"], [missing_hash])

    def test_check_hashes_rejects_invalid_hash(self):
        response = self.client.post(
            "/api/gallery/check-hashes/",
            data={"hashes": ["not-a-valid-sha256"]},
            format="json",
        )
        self.assertEqual(response.status_code, status.HTTP_400_BAD_REQUEST)

    def test_upload_persists_photo_and_skips_duplicate(self):
        with override_settings(STORAGE_ROOT=Path(self.temp_dir.name)):
            image_bytes = _create_test_image_bytes(size=(800, 600))
            expected_hash = hashlib.sha256(image_bytes).hexdigest()

            upload_1 = SimpleUploadedFile(
                "vacation.jpg", image_bytes, content_type="image/jpeg"
            )
            with patch("apps.gallery.views.process_uploaded_photo.delay") as mock_delay:
                with self.captureOnCommitCallbacks(execute=True):
                    response = self.client.post(
                        "/api/gallery/upload/",
                        data={
                            "files": [upload_1],
                            "relative_paths": ["Trips/2026/vacation.jpg"],
                        },
                        format="multipart",
                    )

            self.assertEqual(response.status_code, status.HTTP_202_ACCEPTED)
            payload = response.json()
            self.assertEqual(len(payload["accepted"]), 1)
            self.assertEqual(payload["accepted"][0]["sha256"], expected_hash)
            self.assertEqual(
                payload["accepted"][0]["relative_source_path"],
                "Trips/2026/vacation.jpg",
            )
            mock_delay.assert_called_once()

            photo = Photo.objects.get(sha256=expected_hash)
            self.assertTrue((Path(self.temp_dir.name) / photo.file_path).exists())

            # Re-uploading the exact same file should be skipped as a duplicate
            upload_2 = SimpleUploadedFile(
                "vacation_copy.jpg", image_bytes, content_type="image/jpeg"
            )
            with patch("apps.gallery.views.process_uploaded_photo.delay") as mock_delay_2:
                dup_response = self.client.post(
                    "/api/gallery/upload/",
                    data={"files": [upload_2]},
                    format="multipart",
                )

            self.assertEqual(dup_response.status_code, status.HTTP_202_ACCEPTED)
            self.assertEqual(len(dup_response.json()["accepted"]), 0)
            self.assertEqual(len(dup_response.json()["skipped"]), 1)
            mock_delay_2.assert_not_called()

    def test_upload_rejects_unsupported_extension(self):
        with override_settings(STORAGE_ROOT=Path(self.temp_dir.name)):
            bad_file = SimpleUploadedFile(
                "notes.txt", b"hello world", content_type="text/plain"
            )
            response = self.client.post(
                "/api/gallery/upload/",
                data={"files": [bad_file]},
                format="multipart",
            )
            self.assertEqual(response.status_code, status.HTTP_400_BAD_REQUEST)
            self.assertEqual(len(response.json()["errors"]), 1)

    def test_process_photo_media_generates_webp_thumbnails_and_exif(self):
        storage = StorageService(root=Path(self.temp_dir.name))
        storage.ensure_base_dirs()

        exif = Image.Exif()
        exif[271] = "TestCameraCorp"  # Make
        exif[306] = "2026:07:14 15:30:00"  # DateTime
        image_bytes = _create_test_image_bytes(
            size=(1600, 1200), exif_bytes=exif.tobytes()
        )
        sha256 = hashlib.sha256(image_bytes).hexdigest()
        rel_path = storage.get_original_relative_path(sha256, ".jpg")
        abs_path = storage.resolve_path(rel_path)
        abs_path.parent.mkdir(parents=True, exist_ok=True)
        abs_path.write_bytes(image_bytes)

        photo = Photo.objects.create(
            original_filename="camera.jpg",
            file_path=rel_path,
            sha256=sha256,
            file_size=len(image_bytes),
        )

        result = process_photo_media(str(photo.id), storage=storage)
        photo.refresh_from_db()

        self.assertEqual(photo.media_status, Photo.MediaStatus.COMPLETED)
        self.assertEqual(photo.width, 1600)
        self.assertEqual(photo.height, 1200)
        self.assertIsNotNone(photo.taken_at)
        self.assertEqual(photo.taken_at.year, 2026)
        self.assertEqual(photo.exif_data.get("Make"), "TestCameraCorp")

        thumb_300 = storage.resolve_path(result["thumb_300_path"])
        thumb_1080 = storage.resolve_path(result["thumb_1080_path"])
        self.assertTrue(thumb_300.exists())
        self.assertTrue(thumb_1080.exists())

        with Image.open(thumb_300) as t300:
            self.assertEqual(t300.format, "WEBP")
            self.assertEqual(t300.size, (300, 225))

        with Image.open(thumb_1080) as t1080:
            self.assertEqual(t1080.format, "WEBP")
            self.assertEqual(t1080.size, (1080, 810))
