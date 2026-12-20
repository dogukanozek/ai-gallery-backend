import atexit
import logging
import math
import re
import shutil
import threading
from datetime import datetime, timedelta, timezone as dt_timezone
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
EXIF_OFFSET_KEYS = {
    "DateTimeOriginal": "OffsetTimeOriginal",
    "CreateDate": "OffsetTimeDigitized",
    "DateTimeDigitized": "OffsetTimeDigitized",
    "ModifyDate": "OffsetTime",
    "DateTime": "OffsetTime",
}
EXIF_DATETIME_FORMATS = (
    "%Y:%m:%d %H:%M:%S",
    "%Y-%m-%d %H:%M:%S",
    "%Y-%m-%dT%H:%M:%S",
    "%Y:%m:%d %H:%M",
    "%Y-%m-%d %H:%M",
)
_EXIF_DT_RE = re.compile(
    r"^(?P<base>\d{4}[:-]\d{2}[:-]\d{2}[ T]\d{2}:\d{2}(?::\d{2})?)"
    r"(?:\.\d+)?"
    r"(?P<tz>Z|[+-]\d{2}:?\d{2})?$"
)
_OFFSET_RE = re.compile(r"^(?P<sign>[+-])(?P<hours>\d{2}):?(?P<minutes>\d{2})$")
_MAX_EXIF_STRING_LEN = 2048
_MAX_EXIF_LIST_LEN = 128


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
            self._close_unlocked()
            self._helper = ExifToolHelper(encoding="utf-8")
            self._helper.run()
        return self._helper

    def _close_unlocked(self) -> None:
        if self._helper is not None:
            try:
                self._helper.terminate()
            except Exception as exc:
                logger.debug("Error terminating ExifTool subprocess: %s", exc)
            self._helper = None

    def close(self) -> None:
        with self._lock:
            self._close_unlocked()

    def get_metadata(self, file_path: Path) -> dict[str, Any]:
        with self._lock:
            helper = self._ensure_helper()
            try:
                rows = helper.get_metadata([str(file_path)])
            except Exception as exc:
                if helper.running:
                    logger.debug("ExifTool returned error for %s: %s", file_path, exc)
                    raise
                # Only respawn and retry once if the persistent subprocess actually died
                logger.warning("ExifTool process died; restarting once for %s: %s", file_path, exc)
                self._close_unlocked()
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
                except Exception as exc:
                    if not helper.running:
                        self._close_unlocked()
                    logger.debug("ExifTool preview %s failed for %s: %s", tag, file_path, exc)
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


def _sanitize_key(key: Any) -> str:
    return str(key).replace("\x00", "")


def _sanitize_value(value: Any) -> Any:
    if value is None or isinstance(value, (bool, int)):
        return value
    if isinstance(value, str):
        cleaned = value.replace("\x00", "")
        if len(cleaned) > _MAX_EXIF_STRING_LEN:
            return cleaned[:_MAX_EXIF_STRING_LEN]
        return cleaned
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, bytes):
        if len(value) > 256:
            return f"<bytes:{len(value)}>"
        return value.decode("utf-8", errors="replace").replace("\x00", "")
    if isinstance(value, (list, tuple)):
        return [_sanitize_value(item) for item in value[:_MAX_EXIF_LIST_LEN]]
    if isinstance(value, dict):
        return {_sanitize_key(k): _sanitize_value(v) for k, v in value.items()}
    return _sanitize_value(str(value))


def _parse_tz_offset(tz_str: str | None) -> dt_timezone | None:
    if not tz_str:
        return None
    cleaned = tz_str.strip()
    if cleaned == "Z":
        return dt_timezone.utc
    match = _OFFSET_RE.match(cleaned)
    if not match:
        return None
    hours = int(match.group("hours"))
    minutes = int(match.group("minutes"))
    if hours > 23 or minutes > 59:
        return None
    delta = timedelta(hours=hours, minutes=minutes)
    if match.group("sign") == "-":
        delta = -delta
    return dt_timezone(delta)


def _parse_taken_at(exif_dict: dict[str, Any]) -> datetime | None:
    for key in EXIF_DATE_KEYS:
        raw_val = exif_dict.get(key)
        if not isinstance(raw_val, str):
            continue
        cleaned = raw_val.strip()
        match = _EXIF_DT_RE.match(cleaned)
        if match:
            base = match.group("base")
            tz_info = _parse_tz_offset(match.group("tz"))
        else:
            base = cleaned.split(".")[0].rstrip("Z").strip()
            tz_info = dt_timezone.utc if cleaned.endswith("Z") else None

        if tz_info is None:
            offset_key = EXIF_OFFSET_KEYS.get(key)
            if offset_key and isinstance(exif_dict.get(offset_key), str):
                tz_info = _parse_tz_offset(exif_dict[offset_key])

        for fmt in EXIF_DATETIME_FORMATS:
            try:
                dt = datetime.strptime(base, fmt)
                aware = timezone.make_aware(dt, tz_info or dt_timezone.utc)
                return aware.astimezone(dt_timezone.utc)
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
            parsed[_sanitize_key(tag_name)] = _sanitize_value(value)
        if hasattr(raw_exif, "get_ifd"):
            try:
                exif_ifd = raw_exif.get_ifd(ExifTags.IFD.Exif)
                for tag_id, value in exif_ifd.items():
                    tag_name = ExifTags.TAGS.get(tag_id, str(tag_id))
                    parsed[_sanitize_key(tag_name)] = _sanitize_value(value)
            except Exception as exc:
                logger.debug("Pillow EXIF IFD read failed for %s: %s", file_path, exc)
        return parsed, _parse_taken_at(parsed)


def _group_priority(raw_key: str) -> int:
    if ":" not in raw_key:
        return 1
    group, _ = raw_key.split(":", 1)
    if group in ("EXIF", "ExifIFD"):
        return 0
    if group == "IFD0":
        return 1
    if group == "IFD1":
        return 3
    return 2


def read_exif_metadata(file_path: Path) -> tuple[dict[str, Any], datetime | None]:
    """
    Read sanitized EXIF metadata and capture timestamp using the persistent
    PyExifTool process (falling back to Pillow if exiftool CLI is absent).
    Returns ({}, None) on unreadable/corrupt EXIF instead of aborting thumbnails.
    """
    try:
        if shutil.which("exiftool") is None:
            return _extract_with_pillow_fallback(file_path)

        raw_meta = _exiftool_manager.get_metadata(file_path)
        parsed: dict[str, Any] = {}
        priorities: dict[str, int] = {}
        for key, value in raw_meta.items():
            if key in ("SourceFile",) or key.startswith("File:"):
                continue
            clean_key = _sanitize_key(_normalize_tag_name(key))
            prio = _group_priority(key)
            if clean_key not in parsed or prio < priorities[clean_key]:
                parsed[clean_key] = _sanitize_value(value)
                priorities[clean_key] = prio

        return parsed, _parse_taken_at(parsed)
    except Exception as exc:
        logger.warning("EXIF read failed for %s; continuing without EXIF: %s", file_path, exc)
        return {}, None


def extract_raw_preview_bytes(file_path: Path) -> bytes | None:
    """Extract embedded JPEG preview from a RAW image via persistent ExifTool."""
    if shutil.which("exiftool") is None:
        return None
    return _exiftool_manager.extract_raw_preview_bytes(file_path)


def close_persistent_exiftool() -> None:
    """Terminate the persistent ExifTool subprocess cleanly."""
    _exiftool_manager.close()
