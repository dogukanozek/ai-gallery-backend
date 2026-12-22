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
    "CreationTime",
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
_LOCALIZED_CTIME_RE = re.compile(
    r"^(?:[^\W\d_]+\.?\s+)?(?P<day>\d{1,2})\s+(?P<month>[^\W\d_]+)\.?\s+"
    r"(?P<year>\d{4})\s+(?P<hour>\d{1,2}):(?P<minute>\d{2})(?::(?P<second>\d{2}))?"
    r"(?:\s+(?P<tz>Z|[+-]\d{2}:?\d{2}))?$"
)
_MONTH_NAME_MAP = {
    # English
    "jan": 1, "january": 1,
    "feb": 2, "february": 2,
    "mar": 3, "march": 3,
    "apr": 4, "april": 4,
    "may": 5,
    "jun": 6, "june": 6,
    "jul": 7, "july": 7,
    "aug": 8, "august": 8,
    "sep": 9, "sept": 9, "september": 9,
    "oct": 10, "october": 10,
    "nov": 11, "november": 11,
    "dec": 12, "december": 12,
    # Turkish
    "oca": 1, "ocak": 1,
    "şub": 2, "sub": 2, "şubat": 2, "subat": 2,
    "mart": 3,
    "nis": 4, "nisan": 4,
    "mayıs": 5, "mayis": 5,
    "haz": 6, "haziran": 6,
    "tem": 7, "temmuz": 7,
    "ağu": 8, "agu": 8, "ağustos": 8, "agustos": 8,
    "eyl": 9, "eylül": 9, "eylul": 9,
    "eki": 10, "ekim": 10,
    "kas": 11, "kasım": 11, "kasim": 11,
    "ara": 12, "aralık": 12, "aralik": 12,
}
# Matches: "Screenshot from 2025-12-25 17-34-45", "WhatsApp Image 2025-04-25 at 6.47.49 PM",
# "2025-12-25_17.34.45", etc.
_FILENAME_ISO_DT_RE = re.compile(
    r"(?<!\d)(?P<year>(?:199|20\d)\d)[-_](?P<month>0[1-9]|1[0-2])[-_](?P<day>0[1-9]|[12]\d|3[01])"
    r"(?:[\s_T-]+(?:at[\s_]+)?"
    r"(?P<hour>\d{1,2})[-:.](?P<minute>[0-5]\d)(?:[-:.](?P<second>[0-5]\d))?"
    r"(?:[\s_]*(?P<ampm>[AP]M))?)?(?!\d)",
    re.IGNORECASE,
)
# Matches: "IMG_20250425_143022", "PXL_20250425_143022123", "20250425_143022"
_FILENAME_COMPACT_DT_RE = re.compile(
    r"(?<!\d)(?P<year>(?:199|20\d)\d)(?P<month>0[1-9]|1[0-2])(?P<day>0[1-9]|[12]\d|3[01])"
    r"(?:[-_T](?P<hour>[01]\d|2[0-3])(?P<minute>[0-5]\d)(?P<second>[0-5]\d)?)?(?!\d)"
)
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

        loc_match = _LOCALIZED_CTIME_RE.match(cleaned)
        if loc_match:
            month = _MONTH_NAME_MAP.get(loc_match.group("month").lower())
            if month:
                try:
                    dt = datetime(
                        int(loc_match.group("year")),
                        month,
                        int(loc_match.group("day")),
                        int(loc_match.group("hour")),
                        int(loc_match.group("minute")),
                        int(loc_match.group("second") or 0),
                    )
                    loc_tz = tz_info or _parse_tz_offset(loc_match.group("tz")) or dt_timezone.utc
                    return timezone.make_aware(dt, loc_tz).astimezone(dt_timezone.utc)
                except ValueError:
                    continue
    return None


def parse_date_from_filename(filename: str) -> datetime | None:
    """Extract capture timestamp from common filename patterns (pure in-memory regex)."""
    if not filename:
        return None
    for pattern in (_FILENAME_ISO_DT_RE, _FILENAME_COMPACT_DT_RE):
        match = pattern.search(filename)
        if not match:
            continue
        groups = match.groupdict()
        year = int(groups["year"])
        if not (1990 <= year <= 2100):
            continue
        month = int(groups["month"])
        day = int(groups["day"])
        hour = int(groups["hour"]) if groups.get("hour") is not None else 0
        minute = int(groups["minute"]) if groups.get("minute") is not None else 0
        second = int(groups["second"]) if groups.get("second") is not None else 0
        ampm = (groups.get("ampm") or "").upper()
        if ampm:
            if not (1 <= hour <= 12):
                continue
            if ampm == "PM" and hour != 12:
                hour += 12
            elif ampm == "AM" and hour == 12:
                hour = 0
        elif hour > 23:
            continue
        try:
            dt = datetime(year, month, day, hour, minute, second)
            return timezone.make_aware(dt, dt_timezone.utc)
        except ValueError:
            continue
    return None


def parse_date_from_mtime_ns(mtime_ns: int | None) -> datetime | None:
    """Convert stored source file mtime_ns to UTC datetime without hitting disk."""
    if not mtime_ns or mtime_ns <= 0:
        return None
    try:
        dt = datetime.fromtimestamp(mtime_ns / 1_000_000_000, tz=dt_timezone.utc)
        if 1990 <= dt.year <= 2100:
            return dt
    except (OverflowError, OSError, ValueError):
        pass
    return None


def resolve_photo_taken_at(
    exif_taken_at: datetime | None,
    *,
    filename: str = "",
    source_mtime_ns: int | None = None,
) -> datetime | None:
    """
    Zero-I/O fallback chain for photo timestamp resolution:
    1. EXIF / PNG CreationTime (already parsed)
    2. Date embedded in original filename
    3. Stored source file modification time (source_mtime_ns)
    """
    if exif_taken_at is not None:
        return exif_taken_at
    from_name = parse_date_from_filename(filename)
    if from_name is not None:
        return from_name
    return parse_date_from_mtime_ns(source_mtime_ns)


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
