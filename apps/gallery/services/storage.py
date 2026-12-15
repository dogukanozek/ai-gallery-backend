import hashlib
import os
import tempfile
from pathlib import Path
from typing import Tuple

from django.conf import settings
from django.core.files.uploadedfile import UploadedFile

RAW_IMAGE_EXTENSIONS = {
    ".dng",
    ".cr2",
    ".cr3",
    ".nef",
    ".arw",
    ".orf",
    ".rw2",
    ".raf",
}

SUPPORTED_IMAGE_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".webp",
    ".gif",
    ".bmp",
    ".tif",
    ".tiff",
} | RAW_IMAGE_EXTENSIONS


class UnsupportedMediaError(ValueError):
    """Raised when an uploaded file is not a supported image type."""


class StorageService:
    """Manages local disk storage for originals and generated WebP thumbnails."""

    def __init__(self, root: Path | None = None):
        self.root = Path(root or settings.STORAGE_ROOT)
        self.originals_dir = self.root / "originals"
        self.thumbs_300_dir = self.root / "thumbs_300"
        self.thumbs_1080_dir = self.root / "thumbs_1080"

    def ensure_base_dirs(self) -> None:
        self.originals_dir.mkdir(parents=True, exist_ok=True)
        self.thumbs_300_dir.mkdir(parents=True, exist_ok=True)
        self.thumbs_1080_dir.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def normalize_extension(filename: str) -> str:
        ext = Path(filename).suffix.lower()
        if ext not in SUPPORTED_IMAGE_EXTENSIONS:
            raise UnsupportedMediaError(f"Unsupported image extension: '{ext or 'none'}'")
        return ext

    def get_original_relative_path(self, sha256: str, extension: str) -> str:
        return f"originals/{sha256[:2]}/{sha256}{extension}"

    def get_thumb_relative_path(self, sha256: str, size: int) -> str:
        if size == 300:
            return f"thumbs_300/{sha256[:2]}/{sha256}.webp"
        if size == 1080:
            return f"thumbs_1080/{sha256[:2]}/{sha256}.webp"
        raise ValueError(f"Unsupported thumbnail size: {size}")

    def resolve_path(self, relative_path: str) -> Path:
        return self.root / relative_path

    def stage_upload_and_hash(self, uploaded_file: UploadedFile) -> Tuple[str, int, Path, str]:
        """
        Stream an uploaded file to a temporary file while computing its SHA-256 hash.

        Returns (sha256_hex, file_size, temp_file_path, normalized_extension).
        """
        self.ensure_base_dirs()
        ext = self.normalize_extension(uploaded_file.name)

        hasher = hashlib.sha256()
        total_bytes = 0

        fd, tmp_name = tempfile.mkstemp(prefix="upload_", suffix=ext, dir=self.originals_dir)
        tmp_path = Path(tmp_name)
        try:
            with os.fdopen(fd, "wb") as tmp_file:
                for chunk in uploaded_file.chunks():
                    hasher.update(chunk)
                    tmp_file.write(chunk)
                    total_bytes += len(chunk)
        except Exception:
            tmp_path.unlink(missing_ok=True)
            raise

        return hasher.hexdigest(), total_bytes, tmp_path, ext

    def commit_staged_original(self, tmp_path: Path, sha256: str, extension: str) -> str:
        """Move a staged temporary file into its sharded permanent location."""
        rel_path = self.get_original_relative_path(sha256, extension)
        dest_path = self.resolve_path(rel_path)
        dest_path.parent.mkdir(parents=True, exist_ok=True)
        os.replace(tmp_path, dest_path)
        return rel_path

    @staticmethod
    def discard_staged_file(tmp_path: Path) -> None:
        tmp_path.unlink(missing_ok=True)

    def delete_photo_files(self, photo) -> None:
        """Remove original and thumbnail files for a photo from local storage."""
        for rel_path in (photo.file_path, photo.thumb_300_path, photo.thumb_1080_path):
            if rel_path:
                self.resolve_path(rel_path).unlink(missing_ok=True)
