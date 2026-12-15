import atexit
import logging
import shutil
import threading
from datetime import datetime, timezone as dt_timezone
from pathlib import Path
from typing import Any

from django.utils import timezone

logger = logging.getLogger(__name__)

EXIF_DATE_KEYS = (
    "DateTimeOriginal",
    "CreateDate",
    "DateTimeDigitized",
    "ModifyDate",
    "DateTime",
)
EXIF_DATETIME_FORMATS = (
    "%Y:%m:%d %H:%M:%S",
    "%Y-%m-%d %H:%M:%S",
    "%Y:%m:%d %H:%M",
)


class PersistentExifToolManager:
    """
    Maintains a single persistent exiftool (-stay_open True) subprocess per worker
    process to avoid spawning a new subprocess for every photo.
    """

    def __init__(self):
        self._lock = threading.Lock()
        self._helper: Any = None

    def _ensure_helper(self):
        from exiftool import ExifToolHelper

        if self._helper is None or not self._helper.running:
            self._helper = ExifToolHelper(encoding="utf-8")
            self._helper.run()
        return self._helper

    def close(self) -> None:
        with self._lock:
            if self._helper is not None:
                try:
                    self._helper.terminate()
                except Exception:
                    pass
                self._helper = None

    def get_metadata(self, file_path: Path) -> dict[str, Any]:
        with self._lock:
            helper = self._ensure_helper()
            try:
                rows = helper.get_metadata([str(file_path)])
            except Exception:
                # Retry once with a fresh persistent process if pipe broke
                self._helper = None
                helper = self._ensure_helper()
                rows = helper.get_metadata([str(file_path)])
        return rows[0] if rows else {}

    def extract_raw_preview_bytes(self, file_path: Path) -> bytes | None:
        """Extract embedded JPEG preview from a RAW photo without decoding sensor data."""
        for tag in ("-PreviewImage", "-JpgFromRaw", "-ThumbnailImage"):
            with self._lock:
                helper = self._ensure_helper()
                try:
                    data = helper.execute(
                        "-b", tag, str(file_path), raw_bytes=True
                    )
                except Exception:
                    self._helper = None
                    continue
            if isinstance(data, bytes) and len(data) > 64 and data[:2] == b"\xff\xd8":
                return data
        return None


_exiftool_manager = PersistentExifToolManager()
atexit.register(_exiftool_manager.close)


def _normalize_tag_name(raw_key: str) -> str:
    """Strip ExifTool group prefix (e.g. 'EXIF:Make' -> 'Make')."""
    if ":" in raw_key:
        _, tag = raw_key.split(":", 1)
    else:
        tag = raw_key
    if tag == "ISO":
        return "ISOSpeedRatings"
    return tag


def _sanitize_value(value: Any) -> Any:
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        return value if value == value else None
    if isinstance(value, bytes):
        if len(value) > 256:
            return f"<bytes:{len(value)}>"
        return value.decode("utf-8", errors="replace").rstrip("\x00")
    if isinstance(value, (list, tuple)):
        return [_sanitize_value(item) for item in value]
    if isinstance(value, dict):
        return {str(k): _sanitize_value(v) for k, v in value.items()}
    return str(value)


def _parse_taken_at(exif_dict: dict[str, Any]) -> datetime | None:
    for key in EXIF_DATE_KEYS:
        raw_val = exif_dict.get(key)
        if not isinstance(raw_val, str):
            continue
        # Strip subseconds (.123) or trailing timezone offset (+03:00 / Z) for uniform parsing
        base = raw_val.strip().split(".")[0].split("+")[0].rstrip("Z").strip()
        for fmt in EXIF_DATETIME_FORMATS:
            try:
                dt = datetime.strptime(base, fmt)
                return timezone.make_aware(dt, dt_timezone.utc)
            except ValueError:
                continue
    return None


def _extract_with_pillow_fallback(file_path: Path) -> tuple[dict[str, Any], datetime | None]:
    from PIL import ExifTags, Image

    with Image.open(file_path) as img:
        raw_exif = img.getexif()
        if not raw_exif:
            return {}, None
        parsed: dict[str, Any] = {}
        for tag_id, value in raw_exif.items():
            tag_name = ExifTags.TAGS.get(tag_id, str(tag_id))
            parsed[str(tag_name)] = _sanitize_value(value)
        if hasattr(raw_exif, "get_ifd"):
            try:
                exif_ifd = raw_exif.get_ifd(ExifTags.IFD.Exif)
                for tag_id, value in exif_ifd.items():
                    tag_name = ExifTags.TAGS.get(tag_id, str(tag_id))
                    parsed[str(tag_name)] = _sanitize_value(value)
            except Exception:
                pass
        return parsed, _parse_taken_at(parsed)


def read_exif_metadata(file_path: Path) -> tuple[dict[str, Any], datetime | None]:
    """
    Read sanitized EXIF metadata and capture timestamp using the persistent
    PyExifTool process (falling back to Pillow if exiftool CLI is absent).
    """
    if shutil.which("exiftool") is None:
        return _extract_with_pillow_fallback(file_path)

    raw_meta = _exiftool_manager.get_metadata(file_path)
    parsed: dict[str, Any] = {}
    for key, value in raw_meta.items():
        if key in ("SourceFile",) or key.startswith("File:"):
            continue
        clean_key = _normalize_tag_name(key)
        if clean_key not in parsed:
            parsed[clean_key] = _sanitize_value(value)

    return parsed, _parse_taken_at(parsed)


def extract_raw_preview_bytes(file_path: Path) -> bytes | None:
    """Extract embedded JPEG preview from a RAW image via persistent ExifTool."""
    if shutil.which("exiftool") is None:
        return None
    return _exiftool_manager.extract_raw_preview_bytes(file_path)


def close_persistent_exiftool() -> None:
    """Terminate the persistent ExifTool subprocess cleanly."""
    _exiftool_manager.close()
