import logging
from pathlib import Path
from typing import Any

import blurhash
import pyvips
from django.conf import settings
from PIL import Image

logging.getLogger("pyvips").setLevel(logging.WARNING)

from apps.gallery.services.exif import (
    extract_raw_preview_bytes,
    read_exif_metadata,
)
from apps.gallery.services.storage import RAW_IMAGE_EXTENSIONS, StorageService

ROTATED_EXIF_ORIENTATIONS = {5, 6, 7, 8, "Rotate 90 CW", "Rotate 270 CW", "Mirror horizontal and rotate 270 CW", "Mirror horizontal and rotate 90 CW"}


def _compute_blurhash_from_file(thumb_path: Path) -> str:
    """
    Compute a compact BlurHash string from the saved 300px WebP thumbnail without
    touching or re-reading the full-resolution original image stream.
    """
    tiny = pyvips.Image.thumbnail(str(thumb_path), 32, height=32)
    if tiny.hasalpha():
        tiny = tiny.flatten(background=[15, 17, 21])
    if tiny.bands == 1:
        tiny = tiny.bandjoin([tiny, tiny])
    elif tiny.bands > 3:
        tiny = tiny.extract_band(0, n=3)
    if tiny.interpretation != "srgb":
        tiny = tiny.colourspace("srgb")

    raw_bytes = tiny.write_to_memory()
    pil_tiny = Image.frombytes("RGB", (tiny.width, tiny.height), raw_bytes)
    return blurhash.encode(pil_tiny, x_components=4, y_components=3)


_LIBVIPS_SUPPORTS_KEEP = (pyvips.version(0), pyvips.version(1)) >= (8, 15)


def _webpsave_kwargs(quality: int) -> dict[str, Any]:
    """Use `keep` on libvips >= 8.15 and fall back to `strip` on older versions (e.g. Debian Bookworm 8.14)."""
    if _LIBVIPS_SUPPORTS_KEEP:
        return {"Q": quality, "keep": pyvips.ForeignKeep.NONE}
    return {"Q": quality, "strip": True}


def _save_webp_vips_from_file(
    source_path: Path,
    dest_path: Path,
    max_dimension: int,
    quality: int,
) -> pyvips.Image:
    """Stream-resize from disk using libvips shrink-on-load and write WebP."""
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    thumb = pyvips.Image.thumbnail(
        str(source_path),
        max_dimension,
        height=max_dimension,
        size=pyvips.Size.DOWN,
    )
    thumb.webpsave(str(dest_path), **_webpsave_kwargs(quality))
    return thumb


def _save_webp_vips_from_buffer(
    image_bytes: bytes,
    dest_path: Path,
    max_dimension: int,
    quality: int,
) -> pyvips.Image:
    """Stream-resize from an embedded RAW JPEG preview buffer and write WebP."""
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    thumb = pyvips.Image.thumbnail_buffer(
        image_bytes,
        max_dimension,
        height=max_dimension,
        size=pyvips.Size.DOWN,
    )
    thumb.webpsave(str(dest_path), **_webpsave_kwargs(quality))
    return thumb


def _read_oriented_dimensions(
    source_path: Path,
    exif_data: dict[str, Any],
    fallback_thumb: pyvips.Image,
) -> tuple[int, int]:
    """Read image dimensions without full pixel decode, accounting for EXIF orientation."""
    try:
        header = pyvips.Image.new_from_file(str(source_path), access="sequential")
        w, h = int(header.width), int(header.height)
        orientation = exif_data.get("Orientation")
        if orientation in ROTATED_EXIF_ORIENTATIONS:
            return h, w
        return w, h
    except Exception:
        return int(fallback_thumb.width), int(fallback_thumb.height)


def process_photo_media(photo_id: str, storage: StorageService | None = None) -> dict[str, Any]:
    """
    Extract persistent EXIF metadata, compute BlurHash, and generate streaming
    300px/1080px WebP thumbnails via libvips (pyvips) for an existing Photo.
    """
    from apps.gallery.models import Photo

    storage = storage or StorageService()
    photo = Photo.objects.get(id=photo_id)
    original_path = storage.resolve_path(photo.file_path)

    small_size = settings.THUMB_SMALL_SIZE
    large_size = settings.THUMB_LARGE_SIZE
    webp_quality = settings.THUMB_WEBP_QUALITY

    exif_data, taken_at = read_exif_metadata(original_path)

    thumb_300_rel = storage.get_thumb_relative_path(photo.sha256, small_size)
    thumb_1080_rel = storage.get_thumb_relative_path(photo.sha256, large_size)
    thumb_300_abs = storage.resolve_path(thumb_300_rel)
    thumb_1080_abs = storage.resolve_path(thumb_1080_rel)

    is_raw = original_path.suffix.lower() in RAW_IMAGE_EXTENSIONS
    raw_preview = extract_raw_preview_bytes(original_path) if is_raw else None

    if raw_preview is not None:
        thumb_1080 = _save_webp_vips_from_buffer(
            raw_preview, thumb_1080_abs, large_size, webp_quality
        )
        _save_webp_vips_from_file(
            thumb_1080_abs, thumb_300_abs, small_size, webp_quality
        )
        width, height = _read_oriented_dimensions(original_path, exif_data, thumb_1080)
    else:
        # Decode full original once for 1080px WebP, then derive 300px WebP from it
        thumb_1080 = _save_webp_vips_from_file(
            original_path, thumb_1080_abs, large_size, webp_quality
        )
        _save_webp_vips_from_file(
            thumb_1080_abs, thumb_300_abs, small_size, webp_quality
        )
        width, height = _read_oriented_dimensions(original_path, exif_data, thumb_1080)

    computed_blurhash = _compute_blurhash_from_file(thumb_300_abs)

    photo.width = width
    photo.height = height
    photo.blurhash = computed_blurhash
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
            "blurhash",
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
        "blurhash": computed_blurhash,
        "thumb_300_path": thumb_300_rel,
        "thumb_1080_path": thumb_1080_rel,
    }
