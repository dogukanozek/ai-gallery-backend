from datetime import datetime, timezone as dt_timezone
from pathlib import Path
from typing import Any

from django.conf import settings
from django.utils import timezone
from PIL import ExifTags, Image, ImageOps

from apps.gallery.services.storage import StorageService

EXIF_DATE_KEYS = ("DateTimeOriginal", "DateTimeDigitized", "DateTime")
EXIF_DATETIME_FORMATS = ("%Y:%m:%d %H:%M:%S", "%Y-%m-%d %H:%M:%S")


def _sanitize_exif_value(value: Any) -> Any:
    """Convert Pillow EXIF types (IFDRational, bytes, tuples) into JSON-safe values."""
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        return value if value == value else None  # guard NaN
    if isinstance(value, bytes):
        if len(value) > 256:
            return f"<bytes:{len(value)}>"
        return value.decode("utf-8", errors="replace").rstrip("\x00")
    if isinstance(value, (list, tuple)):
        return [_sanitize_exif_value(item) for item in value]
    if isinstance(value, dict):
        return {str(k): _sanitize_exif_value(v) for k, v in value.items()}
    # Handle PIL.TiffImagePlugin.IFDRational and similar numeric objects
    try:
        return float(value)
    except (TypeError, ValueError, ZeroDivisionError):
        return str(value)


def extract_exif_metadata(image: Image.Image) -> tuple[dict[str, Any], datetime | None]:
    """Extract sanitized EXIF metadata and capture timestamp from a Pillow Image."""
    raw_exif = image.getexif()
    if not raw_exif:
        return {}, None

    parsed: dict[str, Any] = {}
    for tag_id, value in raw_exif.items():
        tag_name = ExifTags.TAGS.get(tag_id, str(tag_id))
        if tag_name == "GPSInfo" and hasattr(raw_exif, "get_ifd"):
            try:
                gps_ifd = raw_exif.get_ifd(tag_id)
                gps_dict = {
                    ExifTags.GPSTAGS.get(k, str(k)): _sanitize_exif_value(v)
                    for k, v in gps_ifd.items()
                }
                parsed["GPSInfo"] = gps_dict
                continue
            except Exception:
                pass
        parsed[str(tag_name)] = _sanitize_exif_value(value)

    # Also pull SubIFD (ExifOffset) tags like DateTimeOriginal, ExposureTime, FNumber, ISOSpeedRatings
    if hasattr(raw_exif, "get_ifd"):
        try:
            exif_ifd = raw_exif.get_ifd(ExifTags.IFD.Exif)
            for tag_id, value in exif_ifd.items():
                tag_name = ExifTags.TAGS.get(tag_id, str(tag_id))
                parsed[str(tag_name)] = _sanitize_exif_value(value)
        except Exception:
            pass

    taken_at = _parse_taken_at(parsed)
    return parsed, taken_at


def _parse_taken_at(exif_dict: dict[str, Any]) -> datetime | None:
    """Parse capture timestamp from common EXIF date fields."""
    for key in EXIF_DATE_KEYS:
        raw_date = exif_dict.get(key)
        if not isinstance(raw_date, str):
            continue
        cleaned = raw_date.strip()
        for fmt in EXIF_DATETIME_FORMATS:
            try:
                dt = datetime.strptime(cleaned, fmt)
                return timezone.make_aware(dt, dt_timezone.utc)
            except ValueError:
                continue
    return None


def _prepare_image_for_webp(image: Image.Image) -> Image.Image:
    """Convert image mode to RGB or RGBA so Pillow can encode WebP reliably."""
    if image.mode in ("RGB", "RGBA"):
        return image
    if image.mode in ("LA", "PA") or (
        image.mode == "P" and "transparency" in image.info
    ):
        return image.convert("RGBA")
    return image.convert("RGB")


def _save_webp_thumbnail(
    source_image: Image.Image,
    dest_path: Path,
    max_dimension: int,
    quality: int | None = None,
) -> None:
    """Create a WebP thumbnail constrained to max_dimension preserving aspect ratio."""
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    thumb = source_image.copy()
    thumb.thumbnail((max_dimension, max_dimension), Image.Resampling.LANCZOS)
    prepared = _prepare_image_for_webp(thumb)
    webp_quality = quality if quality is not None else settings.THUMB_WEBP_QUALITY
    prepared.save(dest_path, format="WEBP", quality=webp_quality, method=4)


def process_photo_media(photo_id: str, storage: StorageService | None = None) -> dict[str, Any]:
    """
    Extract EXIF metadata, normalized dimensions, and 300px/1080px WebP thumbnails
    for an existing Photo record.
    """
    from apps.gallery.models import Photo

    storage = storage or StorageService()
    photo = Photo.objects.get(id=photo_id)
    original_path = storage.resolve_path(photo.file_path)

    small_size = settings.THUMB_SMALL_SIZE
    large_size = settings.THUMB_LARGE_SIZE

    with Image.open(original_path) as img:
        exif_data, taken_at = extract_exif_metadata(img)
        oriented = ImageOps.exif_transpose(img)
        width, height = oriented.size

        thumb_300_rel = storage.get_thumb_relative_path(photo.sha256, small_size)
        thumb_1080_rel = storage.get_thumb_relative_path(photo.sha256, large_size)

        _save_webp_thumbnail(oriented, storage.resolve_path(thumb_300_rel), small_size)
        _save_webp_thumbnail(oriented, storage.resolve_path(thumb_1080_rel), large_size)

    photo.width = width
    photo.height = height
    photo.exif_data = exif_data
    photo.taken_at = taken_at
    photo.thumb_300_path = thumb_300_rel
    photo.thumb_1080_path = thumb_1080_rel
    photo.media_status = Photo.MediaStatus.COMPLETED
    photo.media_error = ""
    photo.save(
        update_fields=[
            "width",
            "height",
            "exif_data",
            "taken_at",
            "thumb_300_path",
            "thumb_1080_path",
            "media_status",
            "media_error",
        ]
    )

    return {
        "photo_id": str(photo.id),
        "width": width,
        "height": height,
        "thumb_300_path": thumb_300_rel,
        "thumb_1080_path": thumb_1080_rel,
    }
