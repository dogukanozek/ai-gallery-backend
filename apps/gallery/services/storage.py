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
    """Raised when an uploaded file is not a supported or valid image."""


def sanitize_filename(name: str, max_length: int = 512) -> str:
    """Strip directory components and NUL bytes, capping to DB column length."""
    cleaned = Path((name or "unnamed").replace("\x00", "")).name.strip()
    if not cleaned:
        cleaned = "unnamed"
    if len(cleaned) > max_length:
        stem = Path(cleaned).stem
        suffix = Path(cleaned).suffix[:32]
        cleaned = f"{stem[: max_length - len(suffix)]}{suffix}"
    return cleaned


def sanitize_relative_path(raw_path: str, max_length: int = 1024) -> str:
    """Normalize separators, drop NUL bytes and '..' segments, cap length."""
    cleaned = (raw_path or "").replace("\x00", "").replace("\\", "/")
    parts = [p for p in cleaned.split("/") if p and p not in (".", "..")]
    result = "/".join(parts)
    if len(result) > max_length:
        result = result[-max_length:]
    return result


class StorageService:
    """Manages local disk storage for originals and generated WebP thumbnails."""

    def __init__(self, root: Path | None = None):
        self.root = Path(root or settings.STORAGE_ROOT)
        self.originals_dir = self.root / "originals"
        self.thumbs_300_dir = self.root / f"thumbs_{settings.THUMB_SMALL_SIZE}"
        self.thumbs_1080_dir = self.root / f"thumbs_{settings.THUMB_LARGE_SIZE}"

    def ensure_base_dirs(self) -> None:
        self.originals_dir.mkdir(parents=True, exist_ok=True)
        self.thumbs_300_dir.mkdir(parents=True, exist_ok=True)
        self.thumbs_1080_dir.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def normalize_extension(filename: str) -> str:
        ext = Path((filename or "").replace("\x00", "")).suffix.lower()
        if ext not in SUPPORTED_IMAGE_EXTENSIONS:
            raise UnsupportedMediaError(f"Unsupported image extension: '{ext or 'none'}'")
        return ext

    def get_original_relative_path(self, sha256: str, extension: str) -> str:
        return f"originals/{sha256[:2]}/{sha256}{extension}"

    def get_thumb_relative_path(self, sha256: str, size: int) -> str:
        small_size = int(getattr(settings, "THUMB_SMALL_SIZE", 300))
        large_size = int(getattr(settings, "THUMB_LARGE_SIZE", 1080))
        if size == small_size:
            return f"thumbs_{small_size}/{sha256[:2]}/{sha256}.webp"
        if size == large_size:
            return f"thumbs_{large_size}/{sha256[:2]}/{sha256}.webp"
        raise ValueError(f"Unsupported thumbnail size: {size}")

    def get_face_crop_relative_path(self, face_id: str) -> str:
        return f"face_crops/{face_id[:2]}/{face_id}.webp"

    def resolve_path(self, relative_or_absolute_path: str) -> Path:
        cleaned = (relative_or_absolute_path or "").replace("\x00", "")
        path = Path(cleaned)
        if path.is_absolute():
            return path
        resolved_root = self.root.resolve(strict=False)
        resolved_target = (resolved_root / path).resolve(strict=False)
        if not resolved_target.is_relative_to(resolved_root):
            raise ValueError(f"Relative path escapes storage root: {relative_or_absolute_path!r}")
        return resolved_target

    def is_managed_path(self, path_str: str) -> bool:
        """Return True if path_str resolves inside STORAGE_ROOT."""
        if not path_str:
            return False
        try:
            resolved_target = self.resolve_path(path_str).resolve(strict=False)
            resolved_root = self.root.resolve(strict=False)
            return resolved_target.is_relative_to(resolved_root)
        except (OSError, ValueError):
            return False

    @staticmethod
    def compute_file_sha256(file_path: Path, chunk_size: int = 1024 * 1024) -> str:
        """Stream a file from disk and return its lowercase SHA-256 hex digest."""
        hasher = hashlib.sha256()
        with open(file_path, "rb") as fh:
            while True:
                chunk = fh.read(chunk_size)
                if not chunk:
                    break
                hasher.update(chunk)
        return hasher.hexdigest()

    def stage_upload_and_hash(self, uploaded_file: UploadedFile) -> Tuple[str, int, Path, str]:
        """
        Stream an uploaded file to a temporary file while computing its SHA-256 hash.

        Enforces non-empty uploads and MAX_UPLOAD_FILE_BYTES.
        Returns (sha256_hex, file_size, temp_file_path, normalized_extension).
        """
        self.ensure_base_dirs()
        ext = self.normalize_extension(uploaded_file.name)
        max_bytes = int(getattr(settings, "MAX_UPLOAD_FILE_BYTES", 150 * 1024 * 1024))

        hasher = hashlib.sha256()
        total_bytes = 0

        fd, tmp_name = tempfile.mkstemp(prefix="upload_", suffix=ext, dir=self.originals_dir)
        tmp_path = Path(tmp_name)
        try:
            with os.fdopen(fd, "wb") as tmp_file:
                for chunk in uploaded_file.chunks():
                    total_bytes += len(chunk)
                    if total_bytes > max_bytes:
                        raise UnsupportedMediaError(
                            f"Uploaded file exceeds maximum allowed size ({max_bytes} bytes)."
                        )
                    hasher.update(chunk)
                    tmp_file.write(chunk)
            if total_bytes == 0:
                raise UnsupportedMediaError("Uploaded file is empty.")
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
        """
        Remove managed original and generated thumbnail files for a photo.

        External/read-only scanned originals outside STORAGE_ROOT are never deleted.
        """
        if getattr(photo, "source_type", "UPLOAD") == "UPLOAD" and self.is_managed_path(
            photo.file_path
        ):
            self.resolve_path(photo.file_path).unlink(missing_ok=True)

        for rel_path in (photo.thumb_300_path, photo.thumb_1080_path):
            if rel_path and self.is_managed_path(rel_path):
                self.resolve_path(rel_path).unlink(missing_ok=True)
