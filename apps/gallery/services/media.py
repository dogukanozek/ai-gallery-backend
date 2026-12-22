import logging
import os
import tempfile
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
    resolve_photo_taken_at,
)
from apps.gallery.services.storage import RAW_IMAGE_EXTENSIONS, StorageService

ROTATED_EXIF_ORIENTATIONS = {
    5,
    6,
    7,
    8,
    "Rotate 90 CW",
    "Rotate 270 CW",
    "Mirror horizontal and rotate 270 CW",
    "Mirror horizontal and rotate 90 CW",
}

_LIBVIPS_SUPPORTS_KEEP = (pyvips.version(0), pyvips.version(1)) >= (8, 15)


def _webpsave_kwargs(quality: int) -> dict[str, Any]:
    """Use `keep` on libvips >= 8.15 and fall back to `strip` on older versions (e.g. Debian Bookworm 8.14)."""
    if _LIBVIPS_SUPPORTS_KEEP:
        return {"Q": quality, "keep": pyvips.ForeignKeep.NONE}
    return {"Q": quality, "strip": True}


def _atomic_webpsave(image: pyvips.Image, dest_path: Path, quality: int) -> None:
    """Write WebP to a sibling temp file and atomically replace dest_path."""
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".tmp_", suffix=".webp", dir=dest_path.parent)
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        image.webpsave(str(tmp_path), **_webpsave_kwargs(quality))
        os.replace(tmp_path, dest_path)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


def _compute_blurhash_from_vips(image: pyvips.Image) -> str:
    """Compute a compact BlurHash string from an in-memory pyvips image."""
    tiny = image.thumbnail_image(32, height=32)
    if tiny.hasalpha():
        tiny = tiny.flatten(background=[15, 17, 21])
    if tiny.bands == 1:
        tiny = tiny.bandjoin([tiny, tiny])
    elif tiny.bands == 2:
        first = tiny.extract_band(0)
        tiny = first.bandjoin([first, first])
    elif tiny.bands > 3:
        tiny = tiny.extract_band(0, n=3)
    if tiny.interpretation != "srgb":
        tiny = tiny.colourspace("srgb")
    tiny = tiny.cast("uchar")

    raw_bytes = tiny.write_to_memory()
    pil_tiny = Image.frombytes("RGB", (tiny.width, tiny.height), raw_bytes)
    return blurhash.encode(pil_tiny, x_components=4, y_components=3)


def _compute_blurhash_from_file(thumb_path: Path) -> str:
    """Compute BlurHash from a thumbnail file on disk."""
    tiny = pyvips.Image.thumbnail(str(thumb_path), 32, height=32)
    return _compute_blurhash_from_vips(tiny)


def _compute_dhash_hex_from_vips(image: pyvips.Image) -> str:
    """Compute a 64-bit perceptual difference hash (dHash) hex string in memory."""
    gray = image.thumbnail_image(9, height=8, size=pyvips.Size.FORCE)
    if gray.hasalpha():
        gray = gray.flatten(background=[15, 17, 21])
    if gray.interpretation != "b-w":
        gray = gray.colourspace("b-w")
    gray = gray.cast("uchar")
    pixels = gray.write_to_memory()
    bits = 0
    for row in range(8):
        offset = row * 9
        for col in range(8):
            bits = (bits << 1) | (1 if pixels[offset + col] > pixels[offset + col + 1] else 0)
    return f"{bits:016x}"


def _save_webp_vips_from_file(
    source_path: Path,
    dest_path: Path,
    max_dimension: int,
    quality: int,
) -> pyvips.Image:
    """Stream-resize from disk using libvips shrink-on-load and atomically write WebP."""
    thumb = pyvips.Image.thumbnail(
        str(source_path),
        max_dimension,
        height=max_dimension,
        size=pyvips.Size.DOWN,
    ).copy_memory()
    _atomic_webpsave(thumb, dest_path, quality)
    return thumb


def _save_webp_vips_from_buffer(
    image_bytes: bytes,
    dest_path: Path,
    max_dimension: int,
    quality: int,
) -> pyvips.Image:
    """Stream-resize from an embedded RAW JPEG preview buffer and atomically write WebP."""
    thumb = pyvips.Image.thumbnail_buffer(
        image_bytes,
        max_dimension,
        height=max_dimension,
        size=pyvips.Size.DOWN,
    ).copy_memory()
    _atomic_webpsave(thumb, dest_path, quality)
    return thumb


def _read_oriented_dimensions(
    source_path: Path,
    exif_data: dict[str, Any],
    fallback_thumb: pyvips.Image,
    *,
    is_raw: bool = False,
) -> tuple[int, int]:
    """Read image dimensions without full pixel decode, accounting for EXIF orientation."""
    orientation = exif_data.get("Orientation")
    if is_raw:
        exif_w = exif_data.get("ExifImageWidth") or exif_data.get("ImageWidth")
        exif_h = exif_data.get("ExifImageHeight") or exif_data.get("ImageHeight")
        try:
            if exif_w and exif_h and int(exif_w) > 320 and int(exif_h) > 240:
                w, h = int(exif_w), int(exif_h)
                if orientation in ROTATED_EXIF_ORIENTATIONS:
                    return h, w
                return w, h
        except (TypeError, ValueError):
            pass

    try:
        header = pyvips.Image.new_from_file(str(source_path), access="sequential")
        w, h = int(header.width), int(header.height)
        if orientation in ROTATED_EXIF_ORIENTATIONS:
            return h, w
        return w, h
    except Exception:
        return int(fallback_thumb.width), int(fallback_thumb.height)


def process_photo_media(photo_id: str, storage: StorageService | None = None) -> dict[str, Any]:
    """
    Extract persistent EXIF metadata, compute BlurHash + dHash, and generate atomic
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
    taken_at = resolve_photo_taken_at(
        taken_at,
        filename=photo.original_filename,
        source_mtime_ns=photo.source_mtime_ns,
    )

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
    else:
        thumb_1080 = _save_webp_vips_from_file(
            original_path, thumb_1080_abs, large_size, webp_quality
        )

    # Derive 300px thumbnail, BlurHash, and perceptual dHash in memory from thumb_1080
    thumb_300 = thumb_1080.thumbnail_image(
        small_size,
        height=small_size,
        size=pyvips.Size.DOWN,
    ).copy_memory()
    _atomic_webpsave(thumb_300, thumb_300_abs, webp_quality)

    width, height = _read_oriented_dimensions(
        original_path, exif_data, thumb_1080, is_raw=is_raw
    )
    computed_blurhash = _compute_blurhash_from_vips(thumb_300)
    try:
        computed_dhash = _compute_dhash_hex_from_vips(thumb_300)
    except Exception as exc:
        logger.debug("dHash calculation failed for %s: %s", photo_id, exc)
        computed_dhash = ""

    photo.width = width
    photo.height = height
    photo.blurhash = computed_blurhash
    photo.dhash_hex = computed_dhash
    photo.exif_data = exif_data
    photo.taken_at = taken_at
    photo.thumb_300_path = thumb_300_rel
    photo.thumb_1080_path = thumb_1080_rel
    photo.media_status = Photo.MediaStatus.COMPLETED
    photo.media_error = ""
    photo.media_retry_count = 0
    photo.save(
        update_fields=[
            "width",
            "height",
            "blurhash",
            "dhash_hex",
            "exif_data",
            "taken_at",
            "thumb_300_path",
            "thumb_1080_path",
            "media_status",
            "media_error",
            "media_retry_count",
        ]
    )

    return {
        "photo_id": str(photo.id),
        "width": width,
        "height": height,
        "blurhash": computed_blurhash,
        "dhash_hex": computed_dhash,
        "thumb_300_path": thumb_300_rel,
        "thumb_1080_path": thumb_1080_rel,
    }
