import hashlib
import io
import tempfile
from pathlib import Path
from unittest.mock import patch

from django.core.files.uploadedfile import SimpleUploadedFile
from django.core.management import call_command
from django.test import SimpleTestCase, TestCase, override_settings
from PIL import Image
from rest_framework import status
from rest_framework.test import APIClient

from apps.gallery.models import Photo
from apps.gallery.services.library_scanner import (
    discover_photo_roots,
    scan_local_library,
)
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


class GalleryManagementAndAlbumTests(TestCase):
    """Tests for Phase 3 photo listing, cursor pagination, bulk actions, media serving, and albums."""

    def setUp(self):
        self.client = APIClient()
        self.temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)
        self.storage = StorageService(root=Path(self.temp_dir.name))
        self.storage.ensure_base_dirs()

    def _create_photo_on_disk(
        self,
        filename: str,
        color: tuple[int, int, int] = (50, 90, 140),
        is_favorite: bool = False,
        relative_source_path: str = "",
    ):
        img_bytes = _create_test_image_bytes(size=(600, 400))
        # Make bytes unique per filename so sha256 is unique
        unique_bytes = img_bytes + filename.encode("utf-8")
        sha256 = hashlib.sha256(unique_bytes).hexdigest()
        rel_path = self.storage.get_original_relative_path(sha256, ".jpg")
        abs_path = self.storage.resolve_path(rel_path)
        abs_path.parent.mkdir(parents=True, exist_ok=True)
        abs_path.write_bytes(img_bytes)

        photo = Photo.objects.create(
            original_filename=filename,
            relative_source_path=relative_source_path or filename,
            file_path=rel_path,
            sha256=sha256,
            file_size=len(img_bytes),
            is_favorite=is_favorite,
        )
        process_photo_media(str(photo.id), storage=self.storage)
        photo.refresh_from_db()
        return photo

    def test_photo_list_cursor_pagination_and_filters(self):
        with override_settings(STORAGE_ROOT=Path(self.temp_dir.name)):
            p1 = self._create_photo_on_disk("beach_sunset.jpg", is_favorite=True)
            p2 = self._create_photo_on_disk("mountain_hike.jpg", is_favorite=False)
            p3 = self._create_photo_on_disk("beach_morning.jpg", is_favorite=True)

            # Cursor pagination with page_size=2
            page1 = self.client.get("/api/gallery/photos/?page_size=2")
            self.assertEqual(page1.status_code, status.HTTP_200_OK)
            data1 = page1.json()
            self.assertEqual(len(data1["results"]), 2)
            self.assertIsNotNone(data1["next"])

            # Follow next cursor URL
            next_path = data1["next"].split("http://testserver")[-1]
            page2 = self.client.get(next_path)
            self.assertEqual(page2.status_code, status.HTTP_200_OK)
            self.assertEqual(len(page2.json()["results"]), 1)

            # Favorite filter
            fav_res = self.client.get("/api/gallery/photos/?favorite=true")
            self.assertEqual(len(fav_res.json()["results"]), 2)

            # Filename search filter
            search_res = self.client.get("/api/gallery/photos/?search=mountain")
            self.assertEqual(len(search_res.json()["results"]), 1)
            self.assertEqual(search_res.json()["results"][0]["id"], str(p2.id))

    def test_bulk_favorite_and_bulk_delete(self):
        with override_settings(STORAGE_ROOT=Path(self.temp_dir.name)):
            p1 = self._create_photo_on_disk("one.jpg")
            p2 = self._create_photo_on_disk("two.jpg")

            fav_resp = self.client.post(
                "/api/gallery/photos/bulk-favorite/",
                data={"photo_ids": [str(p1.id), str(p2.id)], "is_favorite": True},
                format="json",
            )
            self.assertEqual(fav_resp.status_code, status.HTTP_200_OK)
            self.assertEqual(fav_resp.json()["updated_count"], 2)
            self.assertTrue(Photo.objects.get(id=p1.id).is_favorite)

            with self.captureOnCommitCallbacks(execute=True):
                del_resp = self.client.post(
                    "/api/gallery/photos/bulk-delete/",
                    data={"photo_ids": [str(p1.id), str(p2.id)]},
                    format="json",
                )
            self.assertEqual(del_resp.status_code, status.HTTP_200_OK)
            self.assertEqual(del_resp.json()["deleted_count"], 2)
            self.assertEqual(Photo.objects.count(), 0)
            self.assertFalse(self.storage.resolve_path(p1.file_path).exists())
            self.assertFalse(self.storage.resolve_path(p1.thumb_300_path).exists())

    def test_thumbnail_and_original_download_endpoints(self):
        with override_settings(STORAGE_ROOT=Path(self.temp_dir.name)):
            photo = self._create_photo_on_disk("portrait.jpg")

            thumb_resp = self.client.get(f"/api/gallery/photos/{photo.id}/thumb/300/")
            self.assertEqual(thumb_resp.status_code, status.HTTP_200_OK)
            self.assertEqual(thumb_resp["Content-Type"], "image/webp")
            self.assertGreater(len(b"".join(thumb_resp.streaming_content)), 0)

            dl_resp = self.client.get(
                f"/api/gallery/photos/{photo.id}/original/?download=1"
            )
            self.assertEqual(dl_resp.status_code, status.HTTP_200_OK)
            self.assertIn("attachment", dl_resp["Content-Disposition"])
            self.assertIn("portrait.jpg", dl_resp["Content-Disposition"])
            self.assertGreater(len(b"".join(dl_resp.streaming_content)), 0)

    def test_album_crud_and_photo_assignment(self):
        with override_settings(STORAGE_ROOT=Path(self.temp_dir.name)):
            p1 = self._create_photo_on_disk("a1.jpg")
            p2 = self._create_photo_on_disk("a2.jpg")

            create_resp = self.client.post(
                "/api/gallery/albums/",
                data={"title": "Summer 2026", "photo_ids": [str(p1.id)]},
                format="json",
            )
            self.assertEqual(create_resp.status_code, status.HTTP_201_CREATED)
            album_id = create_resp.json()["id"]
            self.assertEqual(create_resp.json()["photo_count"], 1)
            self.assertEqual(create_resp.json()["cover_photo"], str(p1.id))

            add_resp = self.client.post(
                f"/api/gallery/albums/{album_id}/photos/",
                data={"photo_ids": [str(p2.id)], "action": "add"},
                format="json",
            )
            self.assertEqual(add_resp.status_code, status.HTTP_200_OK)
            self.assertEqual(add_resp.json()["photo_count"], 2)

            filtered = self.client.get(f"/api/gallery/photos/?album={album_id}")
            self.assertEqual(len(filtered.json()["results"]), 2)

            patch_resp = self.client.patch(
                f"/api/gallery/albums/{album_id}/",
                data={"title": "Summer Trips"},
                format="json",
            )
            self.assertEqual(patch_resp.status_code, status.HTTP_200_OK)
            self.assertEqual(patch_resp.json()["title"], "Summer Trips")

            del_resp = self.client.delete(f"/api/gallery/albums/{album_id}/")
            self.assertEqual(del_resp.status_code, status.HTTP_204_NO_CONTENT)


class Phase9OptimizationTests(TestCase):
    """Tests for Phase 9 pyvips BlurHash, queue routing, and unified semantic+filter query."""

    def setUp(self):
        self.client = APIClient()
        self.temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)
        self.storage = StorageService(root=Path(self.temp_dir.name))
        self.storage.ensure_base_dirs()

    def test_pyvips_media_processing_generates_blurhash_and_api_returns_it(self):
        img_bytes = _create_test_image_bytes(size=(1200, 800))
        sha256 = hashlib.sha256(img_bytes).hexdigest()
        rel_path = self.storage.get_original_relative_path(sha256, ".jpg")
        abs_path = self.storage.resolve_path(rel_path)
        abs_path.parent.mkdir(parents=True, exist_ok=True)
        abs_path.write_bytes(img_bytes)

        photo = Photo.objects.create(
            original_filename="vips_test.jpg",
            file_path=rel_path,
            sha256=sha256,
            file_size=len(img_bytes),
        )
        result = process_photo_media(str(photo.id), storage=self.storage)
        photo.refresh_from_db()

        self.assertEqual(photo.media_status, Photo.MediaStatus.COMPLETED)
        self.assertTrue(photo.blurhash)
        self.assertGreaterEqual(len(photo.blurhash), 6)
        self.assertEqual(result["blurhash"], photo.blurhash)

        list_resp = self.client.get("/api/gallery/photos/")
        self.assertEqual(list_resp.status_code, status.HTTP_200_OK)
        self.assertEqual(list_resp.json()["results"][0]["blurhash"], photo.blurhash)

    def test_celery_task_routes_isolate_ingest_and_ai_queues(self):
        from django.conf import settings

        routes = settings.CELERY_TASK_ROUTES
        self.assertEqual(
            routes["gallery.process_uploaded_photo"]["queue"], "ingest_fast"
        )
        self.assertEqual(routes["ai_pipeline.run_faces_for_photo"]["queue"], "ai_faces")
        self.assertEqual(routes["ai_pipeline.cluster_faces"]["queue"], "ai_faces")
        self.assertEqual(routes["ai_pipeline.run_ocr_for_photo"]["queue"], "ai_ocr")

    def test_unified_photo_list_combines_semantic_filters_and_cursor_pagination(self):
        from apps.ai_pipeline.interfaces import (
            BaseSemanticEmbedder,
            SemanticEmbeddingResult,
        )
        from apps.ai_pipeline.models import Face

        vec_match = [1.0] + [0.0] * 767
        vec_other = [0.0, 1.0] + [0.0] * 766

        p1 = Photo.objects.create(
            original_filename="match_1.jpg",
            file_path="originals/aa/match_1.jpg",
            sha256="a1" * 32,
            has_text=True,
            ocr_text="Receipt #1",
            semantic_embedding=vec_match,
        )
        p2 = Photo.objects.create(
            original_filename="match_2.jpg",
            file_path="originals/bb/match_2.jpg",
            sha256="b2" * 32,
            has_text=True,
            ocr_text="Receipt #2",
            semantic_embedding=[0.95, 0.31] + [0.0] * 766,
        )
        # Missing face -> should be filtered out by has_faces=true
        Photo.objects.create(
            original_filename="no_face_match.jpg",
            file_path="originals/cc/no_face.jpg",
            sha256="c3" * 32,
            has_text=True,
            semantic_embedding=vec_match,
        )
        # Different vector -> should be filtered out by semantic similarity
        p_diff = Photo.objects.create(
            original_filename="diff.jpg",
            file_path="originals/dd/diff.jpg",
            sha256="d4" * 32,
            has_text=True,
            semantic_embedding=vec_other,
        )
        Face.objects.create(photo=p1, bbox={}, confidence=0.9)
        Face.objects.create(photo=p2, bbox={}, confidence=0.9)
        Face.objects.create(photo=p_diff, bbox={}, confidence=0.9)

        class _QueryEmbedder(BaseSemanticEmbedder):
            def embed_image(self, image_path: Path) -> SemanticEmbeddingResult:
                return SemanticEmbeddingResult(vector=vec_match)

            def embed_text(self, query: str) -> SemanticEmbeddingResult:
                return SemanticEmbeddingResult(vector=vec_match)

        with patch(
            "apps.gallery.views.get_semantic_embedder",
            return_value=_QueryEmbedder(),
        ):
            page1 = self.client.get(
                "/api/gallery/photos/?semantic_query=receipt&has_text=true&has_faces=true&min_similarity=0.5&page_size=1"
            )
            self.assertEqual(page1.status_code, status.HTTP_200_OK)
            d1 = page1.json()
            self.assertEqual(len(d1["results"]), 1)
            self.assertEqual(d1["results"][0]["id"], str(p1.id))
            self.assertIsNotNone(d1["next"])

            next_path = d1["next"].split("http://testserver")[-1]
            page2 = self.client.get(next_path)
            self.assertEqual(page2.status_code, status.HTTP_200_OK)
            d2 = page2.json()
            self.assertEqual(len(d2["results"]), 1)
            self.assertEqual(d2["results"][0]["id"], str(p2.id))
            self.assertIsNone(d2["next"])

    def test_gallery_ai_status_endpoint_returns_aggregate_counts(self):
        Photo.objects.create(
            original_filename="p1.jpg",
            file_path="originals/aa/p1.jpg",
            sha256="e1" * 32,
            media_status=Photo.MediaStatus.FAILED,
            ai_status=Photo.AIStatus.PENDING,
        )
        Photo.objects.create(
            original_filename="p2.jpg",
            file_path="originals/bb/p2.jpg",
            sha256="e2" * 32,
            media_status=Photo.MediaStatus.COMPLETED,
            ai_status=Photo.AIStatus.COMPLETED,
        )
        resp = self.client.get("/api/gallery/ai-status/")
        self.assertEqual(resp.status_code, status.HTTP_200_OK)
        data = resp.json()
        self.assertEqual(data["total"], 2)
        self.assertEqual(data["media_failed"], 1)
        self.assertEqual(data["pending"], 1)
        self.assertEqual(data["completed"], 1)
        self.assertEqual(data["semantic_missing"], 2)
        self.assertIn("semantic_enabled", data)

    def test_webpsave_kwargs_fallback_for_old_libvips(self):
        from apps.gallery.services import media as media_service

        with patch.object(media_service, "_LIBVIPS_SUPPORTS_KEEP", False):
            self.assertEqual(
                media_service._webpsave_kwargs(82),
                {"Q": 82, "strip": True},
            )
        with patch.object(media_service, "_LIBVIPS_SUPPORTS_KEEP", True):
            kwargs = media_service._webpsave_kwargs(82)
            self.assertEqual(kwargs["Q"], 82)
            self.assertIn("keep", kwargs)
            self.assertNotIn("strip", kwargs)

    def test_upload_mini_batch_handles_mixed_valid_duplicate_and_invalid(self):
        with override_settings(STORAGE_ROOT=Path(self.temp_dir.name)):
            img_1 = _create_test_image_bytes(size=(500, 400))
            img_2 = _create_test_image_bytes(size=(600, 400))

            # Pre-seed img_1 as already existing
            existing_hash = hashlib.sha256(img_1).hexdigest()
            Photo.objects.create(
                original_filename="already.jpg",
                file_path=f"originals/aa/{existing_hash}.jpg",
                sha256=existing_hash,
                file_size=len(img_1),
            )

            f_dup = SimpleUploadedFile("dup.jpg", img_1, content_type="image/jpeg")
            f_new = SimpleUploadedFile("fresh.jpg", img_2, content_type="image/jpeg")
            f_bad = SimpleUploadedFile("bad.txt", b"not an image", content_type="text/plain")

            with patch("apps.gallery.views.process_uploaded_photo.delay") as mock_delay:
                with self.captureOnCommitCallbacks(execute=True):
                    resp = self.client.post(
                        "/api/gallery/upload/",
                        data={
                            "files": [f_dup, f_new, f_bad],
                            "relative_paths": ["A/dup.jpg", "B/fresh.jpg", "C/bad.txt"],
                        },
                        format="multipart",
                    )

            self.assertEqual(resp.status_code, status.HTTP_202_ACCEPTED)
            payload = resp.json()
            self.assertEqual(len(payload["skipped"]), 1)
            self.assertEqual(len(payload["accepted"]), 1)
            self.assertEqual(len(payload["errors"]), 1)
            self.assertEqual(
                payload["accepted"][0]["relative_source_path"], "B/fresh.jpg"
            )
            mock_delay.assert_called_once()


class CrossPlatformLibraryScannerTests(TestCase):
    """Tests for cross-platform host directory discovery and zero-copy local scanning."""

    def setUp(self):
        self.client = APIClient()
        self.temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)
        self.root = Path(self.temp_dir.name)
        self.host_home = self.root / "host_home"
        self.storage_root = self.root / "storage"
        self.host_home.mkdir()
        self.storage_root.mkdir()

    def test_discover_photo_roots_supports_xdg_turkish_and_onedrive_and_excludes_storage(self):
        # XDG Linux user-dirs (including a disabled $HOME dir that must be ignored)
        xdg_dir = self.host_home / ".config"
        xdg_dir.mkdir()
        (self.host_home / "ÖzelResimler").mkdir()
        (xdg_dir / "user-dirs.dirs").write_text(
            'XDG_PICTURES_DIR="$HOME/ÖzelResimler"\n'
            'XDG_DESKTOP_DIR="$HOME"\n'
            'XDG_DOWNLOAD_DIR="$HOME/İndirilenler"\n',
            encoding="utf-8",
        )
        (self.host_home / "İndirilenler").mkdir()
        (self.host_home / "Desktop").mkdir()
        (self.host_home / "OneDrive - Personal" / "Pictures").mkdir(parents=True)
        # Nested storage inside Desktop must not be treated as a separate root
        nested_storage = self.host_home / "Desktop" / "my_storage"
        nested_storage.mkdir()

        roots = discover_photo_roots(
            host_home=self.host_home,
            extra_roots=[],
            storage_root=nested_storage,
        )
        discovered_paths = {r.path for r in roots}

        self.assertIn((self.host_home / "ÖzelResimler").resolve(), discovered_paths)
        self.assertIn((self.host_home / "İndirilenler").resolve(), discovered_paths)
        self.assertIn((self.host_home / "Desktop").resolve(), discovered_paths)
        self.assertIn(
            (self.host_home / "OneDrive - Personal" / "Pictures").resolve(),
            discovered_paths,
        )
        self.assertNotIn(self.host_home.resolve(), discovered_paths)
        self.assertNotIn(nested_storage.resolve(), discovered_paths)

    def test_scan_local_library_indexes_without_copy_skips_junk_and_prunes_deleted(self):
        pictures = self.host_home / "Pictures"
        desktop = self.host_home / "Desktop"
        pictures.mkdir()
        desktop.mkdir()

        # Valid photos
        img_a = _create_test_image_bytes(size=(1200, 900))
        img_b = _create_test_image_bytes(size=(800, 600))
        photo_a_path = pictures / "holiday.jpg"
        photo_b_path = desktop / "screenshot.png"
        photo_a_path.write_bytes(img_a)
        photo_b_path.write_bytes(img_b)

        # Junk files that must be ignored
        (pictures / "._holiday.jpg").write_bytes(img_a)
        (pictures / "tiny.png").write_bytes(b"tiny")
        ignored_nm = desktop / "project" / "node_modules"
        ignored_nm.mkdir(parents=True)
        (ignored_nm / "icon.png").write_bytes(img_b)
        nested_storage = desktop / "ai-gallery-backend" / "storage"
        (nested_storage / "thumbs_300").mkdir(parents=True)
        (nested_storage / "thumbs_1080").mkdir(parents=True)
        (nested_storage / "thumbs_300" / "thumb.webp").write_bytes(img_b)

        storage = StorageService(root=self.storage_root)

        with patch("apps.gallery.tasks.process_uploaded_photo.delay") as mock_delay, patch(
            "apps.gallery.services.library_scanner._get_redis_client",
            return_value=None,
        ):
            with self.captureOnCommitCallbacks(execute=True):
                result1 = scan_local_library(
                    host_home=self.host_home,
                    extra_roots=[],
                    storage=storage,
                    min_file_bytes=100,
                )

        self.assertEqual(result1["added"], 2)
        self.assertEqual(result1["errors"], 0)
        self.assertEqual(Photo.objects.filter(source_type=Photo.SourceType.LOCAL_SCAN).count(), 2)
        self.assertEqual(mock_delay.call_count, 2)

        # Originals must NOT be copied into STORAGE_ROOT/originals
        self.assertFalse((self.storage_root / "originals").exists())

        photo_a = Photo.objects.get(original_filename="holiday.jpg")
        self.assertEqual(photo_a.file_path, str(photo_a_path.resolve()))
        self.assertEqual(photo_a.relative_source_path, "Pictures/holiday.jpg")

        # Repeat scan must fast-skip via (file_size, mtime_ns) without re-hashing
        with patch.object(
            StorageService,
            "compute_file_sha256",
            side_effect=AssertionError("Unchanged files should not be re-hashed"),
        ), patch(
            "apps.gallery.services.library_scanner._get_redis_client",
            return_value=None,
        ):
            result2 = scan_local_library(
                host_home=self.host_home,
                extra_roots=[],
                storage=storage,
                min_file_bytes=100,
            )
        self.assertEqual(result2["added"], 0)
        self.assertEqual(result2["skipped"], 2)

        # Moving a file updates its path instead of creating a duplicate
        moved_path = pictures / "holiday_renamed.jpg"
        photo_a_path.rename(moved_path)
        with patch(
            "apps.gallery.services.library_scanner._get_redis_client",
            return_value=None,
        ):
            result3 = scan_local_library(
                host_home=self.host_home,
                extra_roots=[],
                storage=storage,
                min_file_bytes=100,
            )
        self.assertEqual(result3["updated"], 1)
        self.assertEqual(result3["added"], 0)
        photo_a.refresh_from_db()
        self.assertEqual(photo_a.file_path, str(moved_path.resolve()))
        self.assertEqual(photo_a.original_filename, "holiday_renamed.jpg")

        # Deleting a scanned photo in the gallery must NOT delete the host original on disk
        thumb_path = storage.resolve_path(storage.get_thumb_relative_path(photo_a.sha256, 300))
        thumb_path.parent.mkdir(parents=True, exist_ok=True)
        thumb_path.write_bytes(b"webp")
        photo_a.thumb_300_path = storage.get_thumb_relative_path(photo_a.sha256, 300)
        photo_a.save(update_fields=["thumb_300_path"])
        storage.delete_photo_files(photo_a)
        self.assertTrue(moved_path.exists())
        self.assertFalse(thumb_path.exists())
        moved_path.unlink()
        photo_a.delete()

        # Deleting a remaining photo on disk prunes its DB row on next scan
        photo_b_path.unlink()
        with patch(
            "apps.gallery.services.library_scanner._get_redis_client",
            return_value=None,
        ):
            result4 = scan_local_library(
                host_home=self.host_home,
                extra_roots=[],
                storage=storage,
                min_file_bytes=100,
            )
        self.assertEqual(result4["removed"], 1)
        self.assertEqual(Photo.objects.filter(source_type=Photo.SourceType.LOCAL_SCAN).count(), 0)

    def test_scan_local_library_retries_failed_media_and_queues_semantic_backfill(self):
        pictures = self.host_home / "Pictures"
        pictures.mkdir()

        img_a = _create_test_image_bytes(size=(800, 600))
        img_b = _create_test_image_bytes(size=(900, 600))
        path_a = pictures / "failed.jpg"
        path_b = pictures / "needs_semantic.jpg"
        path_a.write_bytes(img_a)
        path_b.write_bytes(img_b)
        st_a = path_a.stat()
        st_b = path_b.stat()

        photo_a = Photo.objects.create(
            source_type=Photo.SourceType.LOCAL_SCAN,
            original_filename="failed.jpg",
            relative_source_path="Pictures/failed.jpg",
            file_path=str(path_a.resolve()),
            sha256=hashlib.sha256(img_a).hexdigest(),
            file_size=st_a.st_size,
            source_mtime_ns=st_a.st_mtime_ns,
            media_status=Photo.MediaStatus.FAILED,
            media_error="old libvips error",
            ai_status=Photo.AIStatus.PENDING,
        )
        photo_b = Photo.objects.create(
            source_type=Photo.SourceType.LOCAL_SCAN,
            original_filename="needs_semantic.jpg",
            relative_source_path="Pictures/needs_semantic.jpg",
            file_path=str(path_b.resolve()),
            sha256=hashlib.sha256(img_b).hexdigest(),
            file_size=st_b.st_size,
            source_mtime_ns=st_b.st_mtime_ns,
            media_status=Photo.MediaStatus.COMPLETED,
            thumb_300_path="thumbs_300/bb/test.webp",
            thumb_1080_path="thumbs_1080/bb/test.webp",
            ai_status=Photo.AIStatus.COMPLETED,
            semantic_embedding=None,
        )

        storage = StorageService(root=self.storage_root)
        with override_settings(AI_ENABLE_SEMANTIC=True), patch(
            "apps.gallery.tasks.process_uploaded_photo.delay"
        ) as mock_media_delay, patch(
            "apps.ai_pipeline.tasks.backfill_semantic_for_photo.delay"
        ) as mock_semantic_delay, patch(
            "apps.gallery.services.library_scanner._get_redis_client",
            return_value=None,
        ):
            result = scan_local_library(
                host_home=self.host_home,
                extra_roots=[],
                storage=storage,
                min_file_bytes=100,
            )

        self.assertEqual(result["retried"], 1)
        self.assertEqual(result["semantic_queued"], 1)
        self.assertEqual(result["skipped"], 0)
        mock_media_delay.assert_called_once_with(str(photo_a.id))
        mock_semantic_delay.assert_called_once_with(str(photo_b.id))
        photo_a.refresh_from_db()
        self.assertEqual(photo_a.media_status, Photo.MediaStatus.PENDING)
        self.assertEqual(photo_a.media_error, "")

    def test_scan_local_library_updates_in_place_modified_file_and_caps_retries(self):
        pictures = self.host_home / "Pictures"
        pictures.mkdir()

        img_v1 = _create_test_image_bytes(size=(600, 400))
        img_v2 = _create_test_image_bytes(size=(1000, 800))
        file_path = pictures / "edited.jpg"
        file_path.write_bytes(img_v1)

        storage = StorageService(root=self.storage_root)
        with patch("apps.gallery.tasks.process_uploaded_photo.delay"), patch(
            "apps.gallery.services.library_scanner._get_redis_client",
            return_value=None,
        ):
            with self.captureOnCommitCallbacks(execute=True):
                scan_local_library(host_home=self.host_home, extra_roots=[], storage=storage, min_file_bytes=100)

        self.assertEqual(Photo.objects.count(), 1)
        original_photo = Photo.objects.get()

        # Modify file in-place (new size/mtime/sha256 at same path)
        file_path.write_bytes(img_v2)
        with patch("apps.gallery.tasks.process_uploaded_photo.delay") as mock_delay, patch(
            "apps.gallery.services.library_scanner._get_redis_client",
            return_value=None,
        ):
            with self.captureOnCommitCallbacks(execute=True):
                res = scan_local_library(host_home=self.host_home, extra_roots=[], storage=storage, min_file_bytes=100)

        self.assertEqual(Photo.objects.count(), 1)
        self.assertEqual(res["updated"], 1)
        self.assertEqual(res["added"], 0)
        original_photo.refresh_from_db()
        self.assertEqual(original_photo.sha256, hashlib.sha256(img_v2).hexdigest())
        mock_delay.assert_called_once_with(str(original_photo.id))

        # Permanently failed file reaching retry cap must NOT re-queue infinitely
        original_photo.media_status = Photo.MediaStatus.FAILED
        original_photo.media_retry_count = 3
        original_photo.save(update_fields=["media_status", "media_retry_count"])
        with patch("apps.gallery.tasks.process_uploaded_photo.delay") as mock_retry_delay, patch(
            "apps.gallery.services.library_scanner._get_redis_client",
            return_value=None,
        ):
            res_capped = scan_local_library(host_home=self.host_home, extra_roots=[], storage=storage, min_file_bytes=100)
        self.assertEqual(res_capped["retried"], 0)
        mock_retry_delay.assert_not_called()

    def test_exif_sanitizer_strips_nul_inf_and_parses_tz_offsets(self):
        from datetime import timezone as dt_timezone
        from apps.gallery.services.exif import _parse_taken_at, _sanitize_value

        sanitized = _sanitize_value(
            {"Make": "Canon\x00Inc", "bad_inf": float("inf"), "raw": b"a\x00b\x00"}
        )
        self.assertEqual(sanitized["Make"], "CanonInc")
        self.assertIsNone(sanitized["bad_inf"])
        self.assertEqual(sanitized["raw"], "ab")

        dt_neg = _parse_taken_at({"DateTimeOriginal": "2024:05:10 14:30:00-05:00"})
        self.assertIsNotNone(dt_neg)
        self.assertEqual(dt_neg.astimezone(dt_timezone.utc).hour, 19)

        dt_pos = _parse_taken_at({"DateTimeOriginal": "2024:05:10 14:30:00+03:00"})
        self.assertIsNotNone(dt_pos)
        self.assertEqual(dt_pos.astimezone(dt_timezone.utc).hour, 11)

        dt_split = _parse_taken_at(
            {"DateTimeOriginal": "2024:05:10 14:30:00", "OffsetTimeOriginal": "+02:00"}
        )
        self.assertIsNotNone(dt_split)
        self.assertEqual(dt_split.astimezone(dt_timezone.utc).hour, 12)

    def test_storage_rejects_relative_path_traversal(self):
        storage = StorageService(root=self.storage_root)
        with self.assertRaises(ValueError):
            storage.resolve_path("../../etc/passwd")

    def test_library_scan_endpoints_and_management_command(self):
        (self.host_home / "Pictures").mkdir()
        with override_settings(
            HOST_HOME_ROOT=str(self.host_home),
            HOST_MEDIA_ROOT=str(self.root / "no_media"),
            AUTO_SCAN_ROOTS=[],
            STORAGE_ROOT=self.storage_root,
        ):
            with patch(
                "apps.gallery.services.library_scanner._get_redis_client",
                return_value=None,
            ):
                status_resp = self.client.get("/api/gallery/library/status/")
                self.assertEqual(status_resp.status_code, status.HTTP_200_OK)
                status_data = status_resp.json()
                self.assertEqual(status_data["status"], "idle")
                self.assertEqual(len(status_data["discovered_roots"]), 1)

            with patch("apps.gallery.views.scan_local_library_task.delay") as mock_delay:
                mock_delay.return_value.id = "scan-task-123"
                trigger_resp = self.client.post("/api/gallery/library/scan/")
                self.assertEqual(trigger_resp.status_code, status.HTTP_202_ACCEPTED)
                self.assertEqual(trigger_resp.json()["task_id"], "scan-task-123")
                mock_delay.assert_called_once_with(force=True)

            out = io.StringIO()
            with patch(
                "apps.gallery.management.commands.scan_library.scan_local_library_task.delay"
            ) as mock_cmd_delay:
                mock_cmd_delay.return_value.id = "cmd-task-456"
                call_command("scan_library", "--enqueue", stdout=out)
                self.assertIn("cmd-task-456", out.getvalue())
                mock_cmd_delay.assert_called_once_with(force=True)

    def test_scan_local_library_prioritizes_newest_photos_first(self):
        import os

        pictures = self.host_home / "Pictures"
        pictures.mkdir()
        old_path = pictures / "old.jpg"
        new_path = pictures / "new.jpg"
        old_path.write_bytes(_create_test_image_bytes(size=(800, 600)))
        new_path.write_bytes(_create_test_image_bytes(size=(900, 600)))
        os.utime(old_path, (1_600_000_000, 1_600_000_000))
        os.utime(new_path, (1_700_000_000, 1_700_000_000))

        storage = StorageService(root=self.storage_root)
        dispatched_ids = []

        with patch(
            "apps.gallery.tasks.process_uploaded_photo.delay",
            side_effect=lambda pid: dispatched_ids.append(pid),
        ), patch(
            "apps.gallery.services.library_scanner._get_redis_client",
            return_value=None,
        ):
            with self.captureOnCommitCallbacks(execute=True):
                scan_local_library(
                    host_home=self.host_home,
                    extra_roots=[],
                    storage=storage,
                    min_file_bytes=100,
                )

        new_photo = Photo.objects.get(original_filename="new.jpg")
        old_photo = Photo.objects.get(original_filename="old.jpg")
        self.assertEqual(dispatched_ids, [str(new_photo.id), str(old_photo.id)])

    def test_scan_skips_code_projects_datasets_and_deep_desktop_trees(self):
        pictures = self.host_home / "Pictures"
        desktop = self.host_home / "Desktop"
        (pictures / "2024" / "Trip" / "Day1").mkdir(parents=True)
        (desktop / "Album").mkdir(parents=True)
        (desktop / "CodeApp").mkdir(parents=True)
        (desktop / "CodeApp" / "package.json").write_text("{}", encoding="utf-8")
        (desktop / "Yazilim" / "L1" / "L2" / "L3").mkdir(parents=True)

        img = _create_test_image_bytes(size=(800, 600))
        img2 = _create_test_image_bytes(size=(810, 600))
        img3 = _create_test_image_bytes(size=(820, 600))
        img4 = _create_test_image_bytes(size=(830, 600))
        (pictures / "2024" / "Trip" / "Day1" / "deep_pic.jpg").write_bytes(img)
        (desktop / "Album" / "desktop_pic.jpg").write_bytes(img2)
        (desktop / "CodeApp" / "app_asset.png").write_bytes(img3)
        (desktop / "Yazilim" / "L1" / "L2" / "L3" / "too_deep.jpg").write_bytes(img4)

        storage = StorageService(root=self.storage_root)
        with patch("apps.gallery.tasks.process_uploaded_photo.delay"), patch(
            "apps.gallery.services.library_scanner._get_redis_client",
            return_value=None,
        ):
            with self.captureOnCommitCallbacks(execute=True):
                result = scan_local_library(
                    host_home=self.host_home,
                    extra_roots=[],
                    storage=storage,
                    min_file_bytes=100,
                )

        self.assertEqual(result["added"], 2)
        filenames = set(Photo.objects.values_list("original_filename", flat=True))
        self.assertEqual(filenames, {"deep_pic.jpg", "desktop_pic.jpg"})


class DetailedGalleryFiltersTests(TestCase):
    """Tests for date range, face count, orientation, folder, camera, and filter-options."""

    def setUp(self):
        self.client = APIClient()

    def test_detailed_photo_filters_and_filter_options(self):
        from datetime import datetime, timezone as dt_timezone
        from apps.ai_pipeline.models import Face

        p_landscape = Photo.objects.create(
            original_filename="mountain.jpg",
            relative_source_path="Pictures/2025/mountain.jpg",
            file_path="originals/11/mountain.jpg",
            sha256="f1" * 32,
            width=1920,
            height=1080,
            taken_at=datetime(2025, 6, 15, 14, 30, tzinfo=dt_timezone.utc),
            exif_data={"Make": "Canon", "Model": "EOS R6"},
        )
        p_portrait = Photo.objects.create(
            original_filename="duo.jpg",
            relative_source_path="Pictures/2024/duo.jpg",
            file_path="originals/22/duo.jpg",
            sha256="f2" * 32,
            width=1080,
            height=1920,
            taken_at=datetime(2024, 3, 10, 10, 0, tzinfo=dt_timezone.utc),
            exif_data={"Make": "Apple", "Model": "iPhone 15"},
        )
        p_square = Photo.objects.create(
            original_filename="group.jpg",
            relative_source_path="Downloads/group.jpg",
            file_path="originals/33/group.jpg",
            sha256="f3" * 32,
            width=1000,
            height=1000,
            taken_at=datetime(2025, 6, 15, 23, 45, tzinfo=dt_timezone.utc),
            exif_data={"Make": "Apple", "Model": "iPhone 15"},
        )

        # 0 faces on p_landscape, 2 faces on p_portrait, 3 faces on p_square
        for i in range(2):
            Face.objects.create(photo=p_portrait, bbox={}, embedding=[0.1] * 512, confidence=0.9)
        for i in range(3):
            Face.objects.create(photo=p_square, bbox={}, embedding=[0.2] * 512, confidence=0.9)

        # Date range inclusive through end of day
        date_resp = self.client.get("/api/gallery/photos/?date_from=2025-06-15&date_to=2025-06-15")
        self.assertEqual(date_resp.status_code, status.HTTP_200_OK)
        self.assertEqual(
            {item["id"] for item in date_resp.json()["results"]},
            {str(p_landscape.id), str(p_square.id)},
        )

        # Face count exact = 2 and exact = 0 and min_faces = 2
        exact2 = self.client.get("/api/gallery/photos/?face_count=2")
        self.assertEqual(
            [item["id"] for item in exact2.json()["results"]],
            [str(p_portrait.id)],
        )
        exact0 = self.client.get("/api/gallery/photos/?face_count=0")
        self.assertEqual(
            [item["id"] for item in exact0.json()["results"]],
            [str(p_landscape.id)],
        )
        min2 = self.client.get("/api/gallery/photos/?min_faces=2")
        self.assertEqual(
            {item["id"] for item in min2.json()["results"]},
            {str(p_portrait.id), str(p_square.id)},
        )

        # Orientation filters
        self.assertEqual(
            [item["id"] for item in self.client.get("/api/gallery/photos/?orientation=landscape").json()["results"]],
            [str(p_landscape.id)],
        )
        self.assertEqual(
            [item["id"] for item in self.client.get("/api/gallery/photos/?orientation=portrait").json()["results"]],
            [str(p_portrait.id)],
        )
        self.assertEqual(
            [item["id"] for item in self.client.get("/api/gallery/photos/?orientation=square").json()["results"]],
            [str(p_square.id)],
        )

        # Folder and camera filters
        self.assertEqual(
            [item["id"] for item in self.client.get("/api/gallery/photos/?folder=Downloads").json()["results"]],
            [str(p_square.id)],
        )
        self.assertEqual(
            [item["id"] for item in self.client.get("/api/gallery/photos/?camera=Canon").json()["results"]],
            [str(p_landscape.id)],
        )

        # Filter options endpoint
        opts_resp = self.client.get("/api/gallery/filter-options/")
        self.assertEqual(opts_resp.status_code, status.HTTP_200_OK)
        opts = opts_resp.json()
        self.assertEqual([y["year"] for y in opts["years"]], [2025, 2024])
        self.assertEqual(
            {f["folder"]: f["count"] for f in opts["folders"]},
            {"Pictures": 2, "Downloads": 1},
        )
        self.assertEqual(
            {c["camera"]: c["count"] for c in opts["cameras"]},
            {"iPhone 15": 2, "EOS R6": 1},
        )

