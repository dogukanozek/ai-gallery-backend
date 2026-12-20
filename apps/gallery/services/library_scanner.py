import json
import logging
import os
import re
import unicodedata
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterator

from django.conf import settings
from django.db import IntegrityError, transaction
from django.db.models import F

from apps.gallery.models import Photo
from apps.gallery.services.storage import SUPPORTED_IMAGE_EXTENSIONS, StorageService
from config.redis_client import get_redis_client

logger = logging.getLogger(__name__)

SCAN_STATE_REDIS_KEY = "gallery:library_scan_state"
SCAN_LOCK_REDIS_KEY = "gallery:library_scan_lock"
SCAN_STATE_TTL_SECONDS = 86400

# Normalized (NFKC + casefold) directory names that commonly store user photos
# across Windows, macOS, and Linux (English, Turkish, and common variants).
STANDARD_PHOTO_DIR_NAMES = {
    "pictures",
    "resimler",
    "photos",
    "fotoğraflar",
    "fotograflar",
    "images",
    "görseller",
    "gorseller",
    "my pictures",
    "dcim",
    "camera",
    "camera roll",
    "saved pictures",
    "screenshots",
    "desktop",
    "masaüstü",
    "masaustu",
    "downloads",
    "i̇ndirilenler",
    "indirilenler",
}

NESTED_PHOTO_SUBPATHS = (
    ("Pictures", "Photos Library.photoslibrary", "originals"),
    ("Pictures", "Photos Library.photoslibrary", "Masters"),
    ("Dropbox", "Camera Uploads"),
    ("Dropbox", "Photos"),
    ("iCloudDrive",),
    ("iCloud Photos",),
)

ONEDRIVE_PHOTO_SUBDIRS = {
    "pictures",
    "resimler",
    "desktop",
    "masaüstü",
    "masaustu",
    "images",
    "camera roll",
    "saved pictures",
    "screenshots",
}

IGNORED_DIR_NAMES = {
    "node_modules",
    ".git",
    ".hg",
    ".svn",
    "__pycache__",
    ".venv",
    "venv",
    ".env",
    ".cache",
    "cache",
    ".thumbnails",
    ".trash",
    "$recycle.bin",
    "system volume information",
    "appdata",
    "library",
    ".npm",
    ".cargo",
    ".gradle",
    ".m2",
    "dist",
    "build",
    "target",
    ".next",
    ".nuxt",
    "site-packages",
    "bower_components",
    "vendor",
    ".idea",
    ".vscode",
    "thumbs",
    "thumbnails",
    "temp",
    "tmp",
    "dataset",
    "datasets",
    "roboflow",
    "yolo",
    "yolov5",
    "yolov8",
    "yolov11",
    "coco",
    "training_data",
    "icons",
    "sprites",
    "textures",
    "__macosx",
}

PROJECT_MARKER_NAMES = {
    ".git",
    "package.json",
    "pyproject.toml",
    "requirements.txt",
    "manage.py",
    "cargo.toml",
    "go.mod",
    "pom.xml",
    "build.gradle",
    "build.gradle.kts",
    "pubspec.yaml",
    "cmakelists.txt",
    "composer.json",
    "gemfile",
    "mix.exs",
    "data.yaml",
    "dataset.yaml",
    ".ai-gallery-ignore",
}

SHALLOW_ROOT_NAMES = {
    "desktop",
    "masaüstü",
    "masaustu",
    "downloads",
    "i̇ndirilenler",
    "indirilenler",
}

_XDG_LINE_RE = re.compile(
    r'^(XDG_PICTURES_DIR|XDG_DESKTOP_DIR|XDG_DOWNLOAD_DIR)\s*=\s*"([^"]+)"'
)


def _normalize_name(name: str) -> str:
    """Normalize directory names across Unicode NFC/NFD and Turkish case rules."""
    cleaned = unicodedata.normalize("NFKC", name).casefold()
    # Turkish uppercase 'İ' lowercases to 'i\u0307'; strip combining dot above
    return cleaned.replace("\u0307", "")


@dataclass(frozen=True)
class DiscoveredRoot:
    label: str
    path: Path


def _parse_xdg_user_dirs(host_home: Path) -> list[DiscoveredRoot]:
    """Read Linux XDG user-dirs.dirs inside the mounted host home if present."""
    config_file = host_home / ".config" / "user-dirs.dirs"
    if not config_file.is_file():
        return []

    label_map = {
        "XDG_PICTURES_DIR": "Pictures",
        "XDG_DESKTOP_DIR": "Desktop",
        "XDG_DOWNLOAD_DIR": "Downloads",
    }
    discovered: list[DiscoveredRoot] = []

    try:
        content = config_file.read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return []

    for raw_line in content.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        match = _XDG_LINE_RE.match(line)
        if not match:
            continue
        key, raw_path = match.groups()
        normalized_raw = raw_path.strip().rstrip("/")
        # Some Linux setups disable a user dir by setting it to "$HOME" itself
        if normalized_raw in ("$HOME", "${HOME}"):
            continue
        if normalized_raw.startswith("$HOME/"):
            candidate = host_home / normalized_raw[len("$HOME/") :]
        elif normalized_raw.startswith("${HOME}/"):
            candidate = host_home / normalized_raw[len("${HOME}/") :]
        else:
            candidate = Path(normalized_raw)

        try:
            resolved_home = host_home.resolve(strict=False)
            resolved_candidate = candidate.resolve(strict=False)
            if not resolved_candidate.is_relative_to(resolved_home):
                continue
        except OSError:
            continue

        if resolved_candidate.is_dir():
            discovered.append(
                DiscoveredRoot(
                    label=label_map.get(key, resolved_candidate.name),
                    path=resolved_candidate,
                )
            )

    return discovered


def _find_matching_subdirs(parent: Path, target_names: set[str]) -> list[Path]:
    """Case-insensitive / Unicode-normalized lookup of direct child directories."""
    if not parent.is_dir():
        return []
    normalized_targets = {_normalize_name(name) for name in target_names}
    matches: list[Path] = []
    try:
        with os.scandir(parent) as entries:
            for entry in entries:
                if entry.name.startswith("."):
                    continue
                if not entry.is_dir(follow_symlinks=False):
                    continue
                if _normalize_name(entry.name) in normalized_targets:
                    matches.append(Path(entry.path))
    except OSError:
        return []
    return matches


def _deduplicate_roots(
    candidates: list[DiscoveredRoot],
    host_home: Path | None,
    storage_root: Path,
) -> list[DiscoveredRoot]:
    """
    Resolve candidate directories, exclude storage_root / host_home itself,
    and drop nested child directories whose parent is already included.
    """
    resolved_storage = storage_root.resolve(strict=False)
    resolved_home = host_home.resolve(strict=False) if host_home else None

    unique: list[tuple[Path, DiscoveredRoot]] = []
    seen_paths: set[Path] = set()

    for item in candidates:
        try:
            resolved = item.path.resolve(strict=True)
        except OSError:
            continue
        if not resolved.is_dir():
            continue
        if resolved == Path("/") or (resolved_home and resolved == resolved_home):
            continue
        if resolved == resolved_storage or resolved.is_relative_to(resolved_storage):
            continue
        if resolved in seen_paths:
            continue
        seen_paths.add(resolved)
        unique.append((resolved, DiscoveredRoot(label=item.label, path=resolved)))

    # Sort shortest path first so parent roots filter out nested duplicates
    unique.sort(key=lambda pair: len(pair[0].parts))
    final_roots: list[DiscoveredRoot] = []
    kept_paths: list[Path] = []

    for resolved, item in unique:
        if any(resolved.is_relative_to(parent) for parent in kept_paths):
            continue
        kept_paths.append(resolved)
        final_roots.append(item)

    return final_roots


def discover_photo_roots(
    host_home: Path | None = None,
    extra_roots: list[Path] | None = None,
    storage_root: Path | None = None,
) -> list[DiscoveredRoot]:
    """
    Auto-discover standard photo directories across Windows, macOS, and Linux
    from a mounted host home directory and any explicit extra roots.
    """
    if host_home is None:
        configured_home = getattr(settings, "HOST_HOME_ROOT", "/host_home")
        host_home = Path(configured_home) if configured_home else None

    storage_root = Path(storage_root or settings.STORAGE_ROOT)
    candidates: list[DiscoveredRoot] = []

    if host_home and host_home.is_dir():
        candidates.extend(_parse_xdg_user_dirs(host_home))

        for subdir in _find_matching_subdirs(host_home, STANDARD_PHOTO_DIR_NAMES):
            candidates.append(DiscoveredRoot(label=subdir.name, path=subdir))

        for parts in NESTED_PHOTO_SUBPATHS:
            nested = host_home.joinpath(*parts)
            if nested.is_dir():
                candidates.append(DiscoveredRoot(label=parts[0], path=nested))

        # Check OneDrive* folders (common on Windows and macOS)
        try:
            with os.scandir(host_home) as entries:
                for entry in entries:
                    if not entry.is_dir(follow_symlinks=False):
                        continue
                    if _normalize_name(entry.name).startswith("onedrive"):
                        for sub in _find_matching_subdirs(
                            Path(entry.path), ONEDRIVE_PHOTO_SUBDIRS
                        ):
                            candidates.append(
                                DiscoveredRoot(
                                    label=f"{entry.name}/{sub.name}",
                                    path=sub,
                                )
                            )
        except OSError:
            pass

    configured_extras = extra_roots
    if configured_extras is None:
        configured_extras = [
            Path(p) for p in getattr(settings, "AUTO_SCAN_ROOTS", []) if p
        ]
        host_media_dir = Path(getattr(settings, "HOST_MEDIA_ROOT", "/host_media"))
        if host_media_dir.is_dir():
            configured_extras.append(host_media_dir)

    for extra in configured_extras:
        if extra.is_dir():
            candidates.append(DiscoveredRoot(label=extra.name or str(extra), path=extra))

    return _deduplicate_roots(
        candidates,
        host_home=host_home,
        storage_root=storage_root,
    )


def _is_gallery_storage_dir(dir_path: Path) -> bool:
    """Avoid scanning an AI-Gallery storage directory (e.g. repo cloned on Desktop)."""
    return (dir_path / "thumbs_300").is_dir() and (dir_path / "thumbs_1080").is_dir()


def _should_skip_directory(dir_path: Path, storage_root_resolved: Path) -> bool:
    name = dir_path.name
    if not name or name.startswith("."):
        return True
    if _normalize_name(name) in IGNORED_DIR_NAMES:
        return True
    try:
        resolved = dir_path.resolve(strict=False)
        if resolved == storage_root_resolved or resolved.is_relative_to(
            storage_root_resolved
        ):
            return True
    except OSError:
        return True
    if (dir_path / ".ai-gallery-ignore").exists():
        return True
    if _is_gallery_storage_dir(dir_path):
        return True
    return False


def iter_candidate_images(
    root: Path,
    *,
    storage_root: Path,
    min_file_bytes: int,
    max_depth: int | None = None,
) -> Iterator[tuple[Path, os.stat_result]]:
    """Yield supported image files and their stat results recursively under root."""
    storage_root_resolved = storage_root.resolve(strict=False)
    stack: list[tuple[Path, int]] = [(root, 0)]

    while stack:
        current_dir, depth = stack.pop()
        try:
            with os.scandir(current_dir) as entries:
                entry_list = list(entries)
        except OSError:
            continue

        # Respect .ai-gallery-ignore at both top-level root (depth == 0) and nested dirs
        if any(entry.name == ".ai-gallery-ignore" for entry in entry_list):
            continue

        # Skip any subdirectory below root that is a software/code/dataset project
        if depth > 0 and any(
            entry.name.lower() in PROJECT_MARKER_NAMES for entry in entry_list
        ):
            continue

        can_descend = max_depth is None or depth < max_depth
        dir_images: list[tuple[Path, os.stat_result]] = []

        for entry in entry_list:
            name = entry.name
            if not name or name.startswith("."):
                continue
            try:
                if entry.is_dir(follow_symlinks=False):
                    if not can_descend:
                        continue
                    child_dir = Path(entry.path)
                    if not _should_skip_directory(child_dir, storage_root_resolved):
                        stack.append((child_dir, depth + 1))
                elif entry.is_file(follow_symlinks=False):
                    ext = Path(name).suffix.lower()
                    if ext not in SUPPORTED_IMAGE_EXTENSIONS:
                        continue
                    st = entry.stat(follow_symlinks=False)
                    if st.st_size < min_file_bytes:
                        continue
                    dir_images.append((Path(entry.path), st))
            except OSError:
                continue

        for item in dir_images:
            yield item


def _build_relative_source_path(
    file_path: Path,
    root: DiscoveredRoot,
    host_home: Path | None,
) -> str:
    if host_home:
        try:
            resolved_home = host_home.resolve(strict=False)
            if file_path.is_relative_to(resolved_home):
                return file_path.relative_to(resolved_home).as_posix()
        except OSError:
            pass
    try:
        rel_to_root = file_path.relative_to(root.path).as_posix()
        return f"{root.label}/{rel_to_root}"
    except ValueError:
        return file_path.name


def _get_redis_client():
    try:
        return get_redis_client()
    except Exception:
        return None


def _save_scan_state(state: dict[str, Any]) -> None:
    client = _get_redis_client()
    if client is None:
        return
    try:
        client.set(SCAN_STATE_REDIS_KEY, json.dumps(state), ex=SCAN_STATE_TTL_SECONDS)
    except Exception:
        logger.debug("Failed to persist library scan state in Redis.", exc_info=True)


def get_scan_state(
    host_home: Path | None = None,
    extra_roots: list[Path] | None = None,
) -> dict[str, Any]:
    """Return latest library scan status along with currently discovered roots."""
    roots = discover_photo_roots(host_home=host_home, extra_roots=extra_roots)
    discovered_payload = [
        {"label": r.label, "path": str(r.path)} for r in roots
    ]

    client = _get_redis_client()
    if client is not None:
        try:
            raw = client.get(SCAN_STATE_REDIS_KEY)
            if raw:
                parsed = json.loads(raw)
                parsed["discovered_roots"] = discovered_payload
                return parsed
        except Exception:
            pass

    return {
        "status": "idle",
        "started_at": None,
        "finished_at": None,
        "discovered_roots": discovered_payload,
        "files_seen": 0,
        "added": 0,
        "updated": 0,
        "skipped": 0,
        "removed": 0,
        "errors": 0,
        "last_error": "",
    }


def scan_local_library(
    *,
    host_home: Path | None = None,
    extra_roots: list[Path] | None = None,
    storage: StorageService | None = None,
    min_file_bytes: int | None = None,
    prune_missing: bool | None = None,
    enqueue_processing: bool = True,
) -> dict[str, Any]:
    """
    Scan auto-discovered OS photo directories without copying originals.

    Unchanged files are skipped via (file_size, mtime_ns) before any SHA-256 read.
    New photos are registered with source_type=LOCAL_SCAN and queued for ingest_fast.
    """
    from apps.gallery.tasks import process_uploaded_photo

    storage = storage or StorageService()
    min_bytes = (
        int(min_file_bytes)
        if min_file_bytes is not None
        else int(getattr(settings, "LIBRARY_SCAN_MIN_FILE_BYTES", 10240))
    )
    should_prune = (
        bool(prune_missing)
        if prune_missing is not None
        else bool(getattr(settings, "LIBRARY_SCAN_PRUNE_MISSING", True))
    )

    if host_home is None:
        configured_home = getattr(settings, "HOST_HOME_ROOT", "/host_home")
        host_home = Path(configured_home) if configured_home else None

    roots = discover_photo_roots(
        host_home=host_home,
        extra_roots=extra_roots,
        storage_root=storage.root,
    )
    discovered_payload = [
        {"label": r.label, "path": str(r.path)} for r in roots
    ]

    started_at = datetime.now(timezone.utc).isoformat()
    state: dict[str, Any] = {
        "status": "scanning",
        "started_at": started_at,
        "finished_at": None,
        "discovered_roots": discovered_payload,
        "files_seen": 0,
        "added": 0,
        "updated": 0,
        "retried": 0,
        "semantic_queued": 0,
        "skipped": 0,
        "removed": 0,
        "errors": 0,
        "last_error": "",
    }
    _save_scan_state(state)

    existing_local_rows = list(
        Photo.objects.filter(source_type=Photo.SourceType.LOCAL_SCAN).values(
            "id",
            "file_path",
            "file_size",
            "source_mtime_ns",
            "sha256",
            "media_status",
            "media_retry_count",
            "media_last_retry_at",
            "semantic_retry_count",
            "ai_status",
            "thumb_300_path",
            "thumb_1080_path",
        )
    )
    known_by_path: dict[str, dict[str, Any]] = {
        row["file_path"]: row for row in existing_local_rows
    }
    max_media_retries = int(getattr(settings, "MEDIA_AUTO_MAX_RETRIES", 3))
    max_semantic_retries = int(getattr(settings, "SEMANTIC_AUTO_MAX_RETRIES", 3))
    retry_cooldown = timedelta(
        seconds=int(getattr(settings, "MEDIA_RETRY_COOLDOWN_SECONDS", 900))
    )
    stale_processing_cutoff = datetime.now(timezone.utc) - timedelta(
        seconds=int(getattr(settings, "MEDIA_STALE_PROCESSING_SECONDS", 1800))
    )
    now_utc = datetime.now(timezone.utc)

    semantic_enabled = bool(getattr(settings, "AI_ENABLE_SEMANTIC", True))
    semantic_missing_ids: set[Any] = (
        set(
            Photo.objects.filter(
                source_type=Photo.SourceType.LOCAL_SCAN,
                media_status=Photo.MediaStatus.COMPLETED,
                ai_status=Photo.AIStatus.COMPLETED,
                semantic_embedding__isnull=True,
                semantic_retry_count__lt=max_semantic_retries,
            ).values_list("id", flat=True)
        )
        if semantic_enabled
        else set()
    )
    seen_paths: set[str] = set()
    reassigned_photo_ids: set[Any] = set()
    retry_media_ids: list[str] = []
    backfill_semantic_ids: list[str] = []
    pending_candidates: list[tuple[int, Path, os.stat_result, DiscoveredRoot]] = []

    shallow_max_depth = int(getattr(settings, "LIBRARY_SCAN_SHALLOW_MAX_DEPTH", 2))

    try:
        for root in roots:
            max_depth = (
                shallow_max_depth
                if _normalize_name(root.label) in SHALLOW_ROOT_NAMES
                or _normalize_name(root.path.name) in SHALLOW_ROOT_NAMES
                else None
            )
            for file_path, st in iter_candidate_images(
                root.path,
                storage_root=storage.root,
                min_file_bytes=min_bytes,
                max_depth=max_depth,
            ):
                path_str = str(file_path)
                seen_paths.add(path_str)
                state["files_seen"] += 1

                known = known_by_path.get(path_str)
                if (
                    known is not None
                    and known["file_size"] == st.st_size
                    and known["source_mtime_ns"] == st.st_mtime_ns
                ):
                    media_status = known["media_status"]
                    retry_count = int(known.get("media_retry_count") or 0)
                    last_retry_at = known.get("media_last_retry_at")
                    cooldown_elapsed = (
                        last_retry_at is None or (now_utc - last_retry_at) >= retry_cooldown
                    )
                    missing_thumbs = (
                        media_status == Photo.MediaStatus.COMPLETED
                        and (not known["thumb_300_path"] or not known["thumb_1080_path"])
                    )
                    stale_processing = (
                        media_status == Photo.MediaStatus.PROCESSING
                        and last_retry_at is not None
                        and last_retry_at < stale_processing_cutoff
                    )
                    can_retry_failed = (
                        media_status == Photo.MediaStatus.FAILED
                        and retry_count < max_media_retries
                        and cooldown_elapsed
                    )
                    if can_retry_failed or missing_thumbs or stale_processing:
                        retry_media_ids.append(str(known["id"]))
                        state["retried"] += 1
                        state["updated"] += 1
                        continue
                    if known["id"] in semantic_missing_ids:
                        backfill_semantic_ids.append(str(known["id"]))
                        state["semantic_queued"] += 1
                        state["updated"] += 1
                        continue
                    state["skipped"] += 1
                    continue

                pending_candidates.append((st.st_mtime_ns, file_path, st, root))

        if retry_media_ids:
            Photo.objects.filter(id__in=retry_media_ids).update(
                media_status=Photo.MediaStatus.PENDING,
                media_error="",
                media_last_retry_at=now_utc,
            )
            if enqueue_processing:
                for pid in retry_media_ids:
                    process_uploaded_photo.delay(pid)

        if backfill_semantic_ids:
            Photo.objects.filter(id__in=backfill_semantic_ids).update(
                semantic_retry_count=F("semantic_retry_count") + 1
            )
            if enqueue_processing:
                from apps.ai_pipeline.tasks import backfill_semantic_for_photo

                for pid in backfill_semantic_ids:
                    backfill_semantic_for_photo.delay(pid)

        # Prioritize newest photos first so recent memories appear & process first
        pending_candidates.sort(key=lambda item: item[0], reverse=True)
        _save_scan_state(state)

        for idx, (_mtime_ns, file_path, st, root) in enumerate(
            pending_candidates, start=1
        ):
            path_str = str(file_path)
            try:
                sha256 = storage.compute_file_sha256(file_path)
            except OSError as exc:
                logger.warning("Could not read %s during scan: %s", path_str, exc)
                state["errors"] += 1
                continue

            rel_source = _build_relative_source_path(file_path, root, host_home)
            existing_photo = Photo.objects.filter(sha256=sha256).first()

            if existing_photo is not None:
                if (
                    existing_photo.source_type == Photo.SourceType.LOCAL_SCAN
                    and existing_photo.file_path != path_str
                    and not Path(existing_photo.file_path).exists()
                ):
                    existing_photo.file_path = path_str
                    existing_photo.original_filename = file_path.name
                    existing_photo.relative_source_path = rel_source
                    existing_photo.file_size = st.st_size
                    existing_photo.source_mtime_ns = st.st_mtime_ns
                    existing_photo.save(
                        update_fields=[
                            "file_path",
                            "original_filename",
                            "relative_source_path",
                            "file_size",
                            "source_mtime_ns",
                        ]
                    )
                    reassigned_photo_ids.add(existing_photo.id)
                    state["updated"] += 1
                else:
                    if (
                        existing_photo.source_type == Photo.SourceType.LOCAL_SCAN
                        and existing_photo.file_path == path_str
                        and existing_photo.source_mtime_ns != st.st_mtime_ns
                    ):
                        Photo.objects.filter(id=existing_photo.id).update(
                            source_mtime_ns=st.st_mtime_ns,
                            file_size=st.st_size,
                        )
                    state["skipped"] += 1
                continue

            existing_at_path = known_by_path.get(path_str)
            if existing_at_path is not None:
                # File was modified in-place at the same path (new sha256/size/mtime).
                # Update the existing Photo record instead of inserting a duplicate row.
                try:
                    old_photo = Photo.objects.filter(id=existing_at_path["id"]).first()
                    if old_photo is not None:
                        old_thumbs = (
                            old_photo.source_type,
                            old_photo.file_path,
                            old_photo.thumb_300_path,
                            old_photo.thumb_1080_path,
                        )
                        with transaction.atomic():
                            old_photo.sha256 = sha256
                            old_photo.file_size = st.st_size
                            old_photo.source_mtime_ns = st.st_mtime_ns
                            old_photo.original_filename = file_path.name
                            old_photo.relative_source_path = rel_source
                            old_photo.thumb_300_path = ""
                            old_photo.thumb_1080_path = ""
                            old_photo.blurhash = ""
                            old_photo.dhash_hex = ""
                            old_photo.semantic_embedding = None
                            old_photo.media_status = Photo.MediaStatus.PENDING
                            old_photo.media_error = ""
                            old_photo.media_retry_count = 0
                            old_photo.semantic_retry_count = 0
                            old_photo.face_status = Photo.AIStatus.PENDING
                            old_photo.ocr_status = Photo.AIStatus.PENDING
                            old_photo.ai_status = Photo.AIStatus.PENDING
                            old_photo.ai_error = ""
                            old_photo.save()
                            photo_id = str(old_photo.id)
                            if enqueue_processing:
                                transaction.on_commit(
                                    lambda pid=photo_id: process_uploaded_photo.delay(pid)
                                )
                            transaction.on_commit(
                                lambda t=old_thumbs: storage.delete_photo_files(
                                    type(
                                        "_StaleThumbs",
                                        (),
                                        {
                                            "source_type": t[0],
                                            "file_path": t[1],
                                            "thumb_300_path": t[2],
                                            "thumb_1080_path": t[3],
                                        },
                                    )()
                                )
                            )
                        state["updated"] += 1
                        continue
                except IntegrityError:
                    state["skipped"] += 1
                    continue

            try:
                with transaction.atomic():
                    photo = Photo.objects.create(
                        source_type=Photo.SourceType.LOCAL_SCAN,
                        original_filename=file_path.name,
                        relative_source_path=rel_source,
                        file_path=path_str,
                        sha256=sha256,
                        file_size=st.st_size,
                        source_mtime_ns=st.st_mtime_ns,
                        media_status=Photo.MediaStatus.PENDING,
                        ai_status=Photo.AIStatus.PENDING,
                    )
                    photo_id = str(photo.id)
                    if enqueue_processing:
                        transaction.on_commit(
                            lambda pid=photo_id: process_uploaded_photo.delay(pid)
                        )
                state["added"] += 1
            except IntegrityError:
                state["skipped"] += 1
            except Exception as exc:
                logger.exception("Failed registering scanned photo %s", path_str)
                state["errors"] += 1

            if idx % 25 == 0:
                _save_scan_state(state)

        if should_prune and roots:
            active_root_paths = [r.path for r in roots if r.path.exists()]
            stale_ids = []
            for path_str, known_row in known_by_path.items():
                photo_id = known_row["id"]
                if path_str in seen_paths or photo_id in reassigned_photo_ids:
                    continue
                candidate = Path(path_str)
                # Only prune when the parent scan root is mounted and visible
                if any(
                    candidate.is_relative_to(active_root)
                    for active_root in active_root_paths
                ) and not candidate.exists():
                    stale_ids.append(photo_id)

            if stale_ids:
                stale_photos = list(
                    Photo.objects.filter(id__in=stale_ids).only(
                        "id", "source_type", "file_path", "thumb_300_path", "thumb_1080_path"
                    )
                )
                file_snapshots = [
                    (p.source_type, p.file_path, p.thumb_300_path, p.thumb_1080_path)
                    for p in stale_photos
                ]
                with transaction.atomic():
                    _, deleted_by_model = Photo.objects.filter(id__in=stale_ids).delete()
                    transaction.on_commit(
                        lambda snaps=file_snapshots: [
                            storage.delete_photo_files(
                                type(
                                    "_StalePhoto",
                                    (),
                                    {
                                        "source_type": s[0],
                                        "file_path": s[1],
                                        "thumb_300_path": s[2],
                                        "thumb_1080_path": s[3],
                                    },
                                )()
                            )
                            for s in snaps
                        ]
                    )
                state["removed"] = deleted_by_model.get("gallery.Photo", 0)

        state["status"] = "completed"
        state["finished_at"] = datetime.now(timezone.utc).isoformat()
        _save_scan_state(state)
        return state
    except Exception as exc:
        logger.exception("Library scan failed: %s", exc)
        state["status"] = "failed"
        state["finished_at"] = datetime.now(timezone.utc).isoformat()
        state["last_error"] = str(exc)
        _save_scan_state(state)
        raise
