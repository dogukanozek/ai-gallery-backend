import os
from pathlib import Path
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")


def _split_csv(value: str, default: list[str]) -> list[str]:
    if not value:
        return default
    return [item.strip() for item in value.split(",") if item.strip()]


SECRET_KEY = os.getenv(
    "DJANGO_SECRET_KEY",
    "dev-insecure-secret-key-change-in-production",
)
DEBUG = os.getenv("DJANGO_DEBUG", "True").lower() in ("1", "true", "yes")
ALLOWED_HOSTS = _split_csv(
    os.getenv("DJANGO_ALLOWED_HOSTS", ""),
    ["localhost", "127.0.0.1", "0.0.0.0"],
)

INSTALLED_APPS = [
    "django.contrib.admin",
    "django.contrib.auth",
    "django.contrib.contenttypes",
    "django.contrib.sessions",
    "django.contrib.messages",
    "django.contrib.staticfiles",
    "django.contrib.postgres",
    # Third-party apps
    "rest_framework",
    "corsheaders",
    # Local apps
    "apps.gallery",
    "apps.ai_pipeline",
]

MIDDLEWARE = [
    "corsheaders.middleware.CorsMiddleware",
    "django.middleware.security.SecurityMiddleware",
    "django.contrib.sessions.middleware.SessionMiddleware",
    "django.middleware.common.CommonMiddleware",
    "django.middleware.csrf.CsrfViewMiddleware",
    "django.contrib.auth.middleware.AuthenticationMiddleware",
    "django.contrib.messages.middleware.MessageMiddleware",
    "django.middleware.clickjacking.XFrameOptionsMiddleware",
]

ROOT_URLCONF = "config.urls"

TEMPLATES = [
    {
        "BACKEND": "django.template.backends.django.DjangoTemplates",
        "DIRS": [],
        "APP_DIRS": True,
        "OPTIONS": {
            "context_processors": [
                "django.template.context_processors.debug",
                "django.template.context_processors.request",
                "django.contrib.auth.context_processors.auth",
                "django.contrib.messages.context_processors.messages",
            ],
        },
    },
]

WSGI_APPLICATION = "config.wsgi.application"
ASGI_APPLICATION = "config.asgi.application"

DATABASES = {
    "default": {
        "ENGINE": "django.db.backends.postgresql",
        "NAME": os.getenv("POSTGRES_DB", "ai_gallery"),
        "USER": os.getenv("POSTGRES_USER", "ai_gallery"),
        "PASSWORD": os.getenv("POSTGRES_PASSWORD", "ai_gallery_dev_password"),
        "HOST": os.getenv("POSTGRES_HOST", "localhost"),
        "PORT": os.getenv("POSTGRES_PORT", "5432"),
        "CONN_MAX_AGE": int(os.getenv("DB_CONN_MAX_AGE", "60")),
    }
}

AUTH_PASSWORD_VALIDATORS = [
    {"NAME": "django.contrib.auth.password_validation.UserAttributeSimilarityValidator"},
    {"NAME": "django.contrib.auth.password_validation.MinimumLengthValidator"},
    {"NAME": "django.contrib.auth.password_validation.CommonPasswordValidator"},
    {"NAME": "django.contrib.auth.password_validation.NumericPasswordValidator"},
]

LANGUAGE_CODE = "en-us"
TIME_ZONE = os.getenv("DJANGO_TIME_ZONE", "UTC")
USE_I18N = True
USE_TZ = True

STATIC_URL = "static/"
DEFAULT_AUTO_FIELD = "django.db.models.BigAutoField"

# Upload & Media processing configuration
DATA_UPLOAD_MAX_NUMBER_FILES = int(
    os.getenv("DJANGO_DATA_UPLOAD_MAX_NUMBER_FILES", "200")
)
STORAGE_ROOT = Path(os.getenv("STORAGE_ROOT", str(BASE_DIR / "storage")))
THUMB_SMALL_SIZE = int(os.getenv("THUMB_SMALL_SIZE", "300"))
THUMB_LARGE_SIZE = int(os.getenv("THUMB_LARGE_SIZE", "1080"))
THUMB_WEBP_QUALITY = int(os.getenv("THUMB_WEBP_QUALITY", "82"))
HASH_CHECK_MAX_BATCH = int(os.getenv("HASH_CHECK_MAX_BATCH", "2000"))

# Cross-platform local library auto-scan configuration
AUTO_SCAN_ENABLED = os.getenv("AUTO_SCAN_ENABLED", "True").lower() in (
    "1",
    "true",
    "yes",
)
AUTO_SCAN_INTERVAL_SECONDS = int(os.getenv("AUTO_SCAN_INTERVAL_SECONDS", "300"))
HOST_HOME_ROOT = os.getenv("HOST_HOME_ROOT", "/host_home")
HOST_MEDIA_ROOT = os.getenv("HOST_MEDIA_ROOT", "/host_media")
AUTO_SCAN_ROOTS = _split_csv(os.getenv("AUTO_SCAN_ROOTS", ""), [])
LIBRARY_SCAN_MIN_FILE_BYTES = int(
    os.getenv("LIBRARY_SCAN_MIN_FILE_BYTES", "10240")
)
LIBRARY_SCAN_PRUNE_MISSING = os.getenv(
    "LIBRARY_SCAN_PRUNE_MISSING", "True"
).lower() in ("1", "true", "yes")

# Pluggable AI adapter configuration & resource limits
AI_CPU_THREADS = int(os.getenv("AI_CPU_THREADS", "2"))
AI_ENABLE_OCR = os.getenv("AI_ENABLE_OCR", "True").lower() in ("1", "true", "yes")
AI_ENABLE_FACES = os.getenv("AI_ENABLE_FACES", "True").lower() in ("1", "true", "yes")
AI_ENABLE_SEMANTIC = os.getenv("AI_ENABLE_SEMANTIC", "True").lower() in (
    "1",
    "true",
    "yes",
)
AI_ENABLE_CAPTION = os.getenv("AI_ENABLE_CAPTION", "False").lower() in (
    "1",
    "true",
    "yes",
)
VLM_ON_DEMAND_ENABLED = os.getenv("VLM_ON_DEMAND_ENABLED", "True").lower() in (
    "1",
    "true",
    "yes",
)
VLM_MAX_CANDIDATES = int(os.getenv("VLM_MAX_CANDIDATES", "8"))
SEARCH_SESSION_TTL_SECONDS = int(os.getenv("SEARCH_SESSION_TTL_SECONDS", "300"))
RRF_K = int(os.getenv("RRF_K", "60"))
OCR_DET_LIMIT_SIDE_LEN = int(os.getenv("OCR_DET_LIMIT_SIDE_LEN", "640"))
OCR_REC_BATCH_NUM = max(1, int(os.getenv("OCR_REC_BATCH_NUM", "1")))

AI_FACE_ADAPTER = os.getenv(
    "AI_FACE_ADAPTER",
    "apps.ai_pipeline.adapters.face_insightface.InsightFaceAnalyzer",
)
FACE_MODEL_NAME = os.getenv("FACE_MODEL_NAME", "buffalo_l")
FACE_MIN_CONFIDENCE = float(os.getenv("FACE_MIN_CONFIDENCE", "0.45"))
FACE_DET_SIZE = int(os.getenv("FACE_DET_SIZE", "640"))
FACE_CLUSTER_DISTANCE_THRESHOLD = float(
    os.getenv("FACE_CLUSTER_DISTANCE_THRESHOLD", "0.58")
)
AI_OCR_ADAPTER = os.getenv(
    "AI_OCR_ADAPTER",
    "apps.ai_pipeline.adapters.ocr_rapid.RapidOCRAnalyzer",
)
OCR_MIN_CONFIDENCE = float(os.getenv("OCR_MIN_CONFIDENCE", "0.5"))
AI_EMBEDDER_ADAPTER = os.getenv(
    "AI_EMBEDDER_ADAPTER",
    "apps.ai_pipeline.adapters.embedder_siglip2.SigLIP2ONNXAdapter",
)
AI_CAPTION_ADAPTER = os.getenv(
    "AI_CAPTION_ADAPTER",
    "apps.ai_pipeline.adapters.caption_smolvlm.SmolVLM256Adapter",
)
SMOLVLM_REPO_ID = os.getenv(
    "SMOLVLM_REPO_ID", "HuggingFaceTB/SmolVLM-256M-Instruct"
)
SMOLVLM_MAX_NEW_TOKENS = int(os.getenv("SMOLVLM_MAX_NEW_TOKENS", "60"))
SIGLIP2_REPO_ID = os.getenv(
    "SIGLIP2_REPO_ID", "onnx-community/siglip2-base-patch16-224-ONNX"
)
SIGLIP2_VISION_FILE = os.getenv(
    "SIGLIP2_VISION_FILE", "onnx/vision_model_int8.onnx"
)
SIGLIP2_TEXT_FILE = os.getenv(
    "SIGLIP2_TEXT_FILE", "onnx/text_model_int8.onnx"
)
SEMANTIC_MIN_SIMILARITY = float(os.getenv("SEMANTIC_MIN_SIMILARITY", "0.09"))
CLIP_VISION_MODEL = os.getenv(
    "CLIP_VISION_MODEL", "Qdrant/clip-ViT-B-32-vision"
)
CLIP_TEXT_MODEL = os.getenv("CLIP_TEXT_MODEL", "Qdrant/clip-ViT-B-32-text")
SIMILAR_FRAMES_THRESHOLD = float(
    os.getenv("SIMILAR_FRAMES_THRESHOLD", "0.90")
)

# CORS configuration
CORS_ALLOWED_ORIGINS = _split_csv(
    os.getenv("CORS_ALLOWED_ORIGINS", ""),
    ["http://localhost:5173", "http://127.0.0.1:5173"],
)

# Pure JSON REST configuration (single-user local mode; no session/CSRF auth dependency)
REST_FRAMEWORK = {
    "DEFAULT_AUTHENTICATION_CLASSES": [],
    "DEFAULT_PERMISSION_CLASSES": [
        "rest_framework.permissions.AllowAny",
    ],
    "DEFAULT_RENDERER_CLASSES": [
        "rest_framework.renderers.JSONRenderer",
    ],
}

# Celery configuration
from kombu import Queue

CELERY_BROKER_URL = os.getenv("CELERY_BROKER_URL", "redis://localhost:6379/0")
CELERY_RESULT_BACKEND = os.getenv("CELERY_RESULT_BACKEND", "redis://localhost:6379/1")
CELERY_ACCEPT_CONTENT = ["json"]
CELERY_TASK_SERIALIZER = "json"
CELERY_RESULT_SERIALIZER = "json"
CELERY_TIMEZONE = TIME_ZONE
CELERY_WORKER_PREFETCH_MULTIPLIER = 1
CELERY_TASK_ACKS_LATE = True
CELERY_TASK_REJECT_ON_WORKER_LOST = True
CELERY_TASK_SOFT_TIME_LIMIT = int(os.getenv("CELERY_TASK_SOFT_TIME_LIMIT", "300"))
CELERY_TASK_TIME_LIMIT = int(os.getenv("CELERY_TASK_TIME_LIMIT", "360"))
CELERY_BROKER_CONNECTION_RETRY_ON_STARTUP = True
CELERY_TASK_QUEUES = (
    Queue("ingest_fast"),
    Queue("ai_faces"),
    Queue("ai_ocr"),
    Queue("ai_inference"),
    Queue("vlm_on_demand"),
    Queue("celery"),
)
CELERY_TASK_DEFAULT_QUEUE = "ingest_fast"
CELERY_TASK_ROUTES = {
    "gallery.process_uploaded_photo": {"queue": "ingest_fast"},
    "gallery.scan_local_library": {"queue": "ingest_fast"},
    "ai_pipeline.run_faces_for_photo": {"queue": "ai_faces"},
    "ai_pipeline.cluster_faces": {"queue": "ai_faces"},
    "ai_pipeline.run_ocr_for_photo": {"queue": "ai_ocr"},
    "ai_pipeline.run_for_photo": {"queue": "ai_inference"},
    "ai_pipeline.backfill_semantic_for_photo": {"queue": "ai_inference"},
    "ai_pipeline.run_vlm_on_demand": {"queue": "vlm_on_demand"},
}
CELERY_BEAT_SCHEDULE = (
    {
        "auto-scan-local-library": {
            "task": "gallery.scan_local_library",
            "schedule": AUTO_SCAN_INTERVAL_SECONDS,
        }
    }
    if AUTO_SCAN_ENABLED and AUTO_SCAN_INTERVAL_SECONDS > 0
    else {}
)
