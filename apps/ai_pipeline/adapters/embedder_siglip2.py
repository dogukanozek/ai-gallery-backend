from pathlib import Path
import threading
import unicodedata
from typing import Any

import numpy as np
from django.conf import settings
from PIL import Image, ImageOps

from apps.ai_pipeline.interfaces import (
    BaseSemanticEmbedder,
    SemanticEmbeddingResult,
)


def normalize_turkish_lower(text: str) -> str:
    """Lowercase safely across Turkish 'İ'/'I' and NFC/NFD combining dots."""
    return unicodedata.normalize("NFKC", text or "").replace("İ", "i").replace("I", "ı").casefold().replace("\u0307", "")


def l2_normalize(vector: Any, expected_dim: int | None = None) -> list[float]:
    """L2-normalize a vector, rejecting zero-norm, non-finite, or wrong-dimension vectors."""
    arr = np.asarray(vector, dtype=np.float32).reshape(-1)
    if expected_dim is not None and arr.size != expected_dim:
        raise ValueError(f"Expected embedding dimension {expected_dim}, got {arr.size}.")
    if not np.all(np.isfinite(arr)):
        return []
    norm = float(np.linalg.norm(arr))
    if not np.isfinite(norm) or norm <= 0.0:
        return []
    return (arr / norm).tolist()


_l2_normalize = l2_normalize


class SigLIP2ONNXAdapter(BaseSemanticEmbedder):
    """
    768-d multilingual SigLIP 2 image-text semantic embedder backed by
    quantized ONNX Runtime models (vision and text loaded independently).
    """

    IMAGE_SIZE = 224
    MAX_TEXT_LENGTH = 64
    PAD_TOKEN_ID = 0
    EOS_TOKEN_ID = 1
    embedding_dim = 768

    def __init__(
        self,
        repo_id: str | None = None,
        vision_filename: str | None = None,
        text_filename: str | None = None,
        tokenizer_filename: str = "tokenizer.json",
        cache_dir: str | Path | None = None,
    ):
        self._lock = threading.Lock()
        self._vision_session: Any = None
        self._text_session: Any = None
        self._tokenizer: Any = None

        self.repo_id = repo_id or getattr(
            settings,
            "SIGLIP2_REPO_ID",
            "onnx-community/siglip2-base-patch16-224-ONNX",
        )
        self.vision_filename = vision_filename or getattr(
            settings,
            "SIGLIP2_VISION_FILE",
            "onnx/vision_model_int8.onnx",
        )
        self.text_filename = text_filename or getattr(
            settings,
            "SIGLIP2_TEXT_FILE",
            "onnx/text_model_int8.onnx",
        )
        self.tokenizer_filename = tokenizer_filename
        self.cache_dir = Path(
            cache_dir
            or getattr(
                settings,
                "SIGLIP2_CACHE_PATH",
                settings.STORAGE_ROOT / "models" / "siglip2",
            )
        )
        self.cpu_threads = int(getattr(settings, "AI_CPU_THREADS", 2))

    def _resolve_file(self, filename: str) -> str:
        local_path = self.cache_dir / filename
        if local_path.exists() and local_path.stat().st_size > 0:
            return str(local_path)

        from huggingface_hub import hf_hub_download

        self.cache_dir.mkdir(parents=True, exist_ok=True)
        return hf_hub_download(
            repo_id=self.repo_id,
            filename=filename,
            local_dir=str(self.cache_dir),
        )

    def _create_session(self, model_path: str):
        import onnxruntime as ort

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = max(1, self.cpu_threads)
        opts.inter_op_num_threads = 1
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        return ort.InferenceSession(
            model_path,
            sess_options=opts,
            providers=["CPUExecutionProvider"],
        )

    def _get_vision(self):
        if self._vision_session is None:
            with self._lock:
                if self._vision_session is None:
                    model_path = self._resolve_file(self.vision_filename)
                    self._vision_session = self._create_session(model_path)
        return self._vision_session

    def _get_text(self):
        if self._text_session is None:
            with self._lock:
                if self._text_session is None:
                    model_path = self._resolve_file(self.text_filename)
                    self._text_session = self._create_session(model_path)
        return self._text_session

    def _get_tokenizer(self):
        if self._tokenizer is None:
            with self._lock:
                if self._tokenizer is None:
                    from tokenizers import Tokenizer

                    tok_path = self._resolve_file(self.tokenizer_filename)
                    self._tokenizer = Tokenizer.from_file(tok_path)
        return self._tokenizer

    def _preprocess_image(self, image_path: Path) -> np.ndarray:
        is_thumb = "thumbs_" in image_path.parts
        with Image.open(image_path) as img:
            rgb = (img if is_thumb else ImageOps.exif_transpose(img)).convert("RGB")
            resized = rgb.resize(
                (self.IMAGE_SIZE, self.IMAGE_SIZE),
                Image.Resampling.BILINEAR,
            )
            arr = np.asarray(resized, dtype=np.float32)

        # SiglipImageProcessor: rescale 1/255, normalize mean=0.5 std=0.5 -> [-1, 1]
        arr = (arr * (1.0 / 255.0) - 0.5) / 0.5
        # HWC -> NCHW
        return np.transpose(arr, (2, 0, 1))[np.newaxis, ...].astype(np.float32)

    def _tokenize_text(self, query: str) -> np.ndarray:
        tokenizer = self._get_tokenizer()
        normalized = unicodedata.normalize("NFKC", query).replace("İ", "i").lower().replace("\u0307", "")
        encoding = tokenizer.encode(normalized, add_special_tokens=True)
        ids = list(encoding.ids[: self.MAX_TEXT_LENGTH])
        if self.EOS_TOKEN_ID not in ids:
            non_pad = [tid for tid in ids if tid != self.PAD_TOKEN_ID]
            non_pad = non_pad[: self.MAX_TEXT_LENGTH - 1]
            non_pad.append(self.EOS_TOKEN_ID)
            ids = non_pad
        if len(ids) < self.MAX_TEXT_LENGTH:
            ids.extend([self.PAD_TOKEN_ID] * (self.MAX_TEXT_LENGTH - len(ids)))
        return np.asarray([ids], dtype=np.int64)

    def embed_image(self, image_path: Path) -> SemanticEmbeddingResult:
        session = self._get_vision()
        pixel_values = self._preprocess_image(image_path)
        outputs = session.run(["pooler_output"], {"pixel_values": pixel_values})
        if not outputs or len(outputs[0]) == 0:
            return SemanticEmbeddingResult(vector=[])
        return SemanticEmbeddingResult(
            vector=l2_normalize(outputs[0][0], expected_dim=self.embedding_dim)
        )

    def embed_text(self, query: str) -> SemanticEmbeddingResult:
        cleaned = (query or "").strip()
        if not cleaned:
            return SemanticEmbeddingResult(vector=[])
        session = self._get_text()
        input_ids = self._tokenize_text(cleaned)
        outputs = session.run(["pooler_output"], {"input_ids": input_ids})
        if not outputs or len(outputs[0]) == 0:
            return SemanticEmbeddingResult(vector=[])
        return SemanticEmbeddingResult(
            vector=l2_normalize(outputs[0][0], expected_dim=self.embedding_dim)
        )
