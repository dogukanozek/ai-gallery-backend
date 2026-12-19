from pathlib import Path
from typing import Any

import numpy as np
from django.conf import settings
from PIL import Image, ImageOps

from apps.ai_pipeline.interfaces import (
    BaseCaptionAnalyzer,
    CaptionResult,
    VLMVerificationResult,
)


class SmolVLM256Adapter(BaseCaptionAnalyzer):
    """
    Lightweight ~179 MB ONNX Runtime VLM captioner backed by
    HuggingFaceTB/SmolVLM-256M-Instruct (vision_encoder_q4 + embed_tokens_int8 + decoder_model_merged_q4).
    """

    model_name = "HuggingFaceTB/SmolVLM-256M-Instruct"
    model_version = "q4-v1"
    IMAGE_SIZE = 512
    IMAGE_TOKEN_ID = 49190
    EOS_TOKEN_ID = 2
    END_OF_UTTERANCE_ID = 49279
    NUM_IMAGE_TOKENS = 64
    NUM_LAYERS = 30
    DEFAULT_PROMPT = "What is in this image?"

    def __init__(
        self,
        repo_id: str | None = None,
        cache_dir: str | Path | None = None,
        max_new_tokens: int | None = None,
    ):
        self._vision: Any = None
        self._embed: Any = None
        self._decoder: Any = None
        self._tokenizer: Any = None

        self.repo_id = repo_id or getattr(
            settings,
            "SMOLVLM_REPO_ID",
            "HuggingFaceTB/SmolVLM-256M-Instruct",
        )
        self.cache_dir = Path(
            cache_dir
            or getattr(
                settings,
                "SMOLVLM_CACHE_PATH",
                settings.STORAGE_ROOT / "models" / "smolvlm256",
            )
        )
        self.max_new_tokens = int(
            max_new_tokens
            or getattr(settings, "SMOLVLM_MAX_NEW_TOKENS", 45)
        )
        self.cpu_threads = int(getattr(settings, "AI_CPU_THREADS", 4))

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

    def _create_session(self, filename: str):
        import onnxruntime as ort

        model_path = self._resolve_file(filename)
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = max(1, self.cpu_threads)
        opts.inter_op_num_threads = 1
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        return ort.InferenceSession(
            model_path,
            sess_options=opts,
            providers=["CPUExecutionProvider"],
        )

    def _ensure_loaded(self):
        if self._vision is None:
            self._vision = self._create_session("onnx/vision_encoder_q4.onnx")
        if self._embed is None:
            self._embed = self._create_session("onnx/embed_tokens_int8.onnx")
        if self._decoder is None:
            self._decoder = self._create_session("onnx/decoder_model_merged_q4.onnx")
        if self._tokenizer is None:
            from tokenizers import Tokenizer

            tok_path = self._resolve_file("tokenizer.json")
            self._tokenizer = Tokenizer.from_file(tok_path)

    def _preprocess_image(self, image_path: Path) -> tuple[np.ndarray, np.ndarray]:
        with Image.open(image_path) as img:
            rgb = ImageOps.exif_transpose(img).convert("RGB").resize(
                (self.IMAGE_SIZE, self.IMAGE_SIZE),
                Image.Resampling.BILINEAR,
            )
            arr = (np.asarray(rgb, dtype=np.float32) / 255.0 - 0.5) / 0.5
        pixel_values = np.transpose(arr, (2, 0, 1))[None, None, ...].astype(np.float32)
        pixel_mask = np.ones((1, 1, self.IMAGE_SIZE, self.IMAGE_SIZE), dtype=bool)
        return pixel_values, pixel_mask

    def _generate(self, image_path: Path, prompt: str, max_new_tokens: int | None = None) -> str:
        self._ensure_loaded()
        pixel_values, pixel_mask = self._preprocess_image(image_path)
        image_features = self._vision.run(
            ["image_features"],
            {"pixel_values": pixel_values, "pixel_attention_mask": pixel_mask},
        )[0]

        prefix_ids = self._tokenizer.encode(
            "<|im_start|>User:", add_special_tokens=False
        ).ids
        suffix_ids = self._tokenizer.encode(
            f"{prompt}<end_of_utterance>\nAssistant:",
            add_special_tokens=False,
        ).ids
        input_ids = np.asarray(
            [prefix_ids + [self.IMAGE_TOKEN_ID] * self.NUM_IMAGE_TOKENS + suffix_ids],
            dtype=np.int64,
        )
        inputs_embeds = self._embed.run(["inputs_embeds"], {"input_ids": input_ids})[0]
        img_start = len(prefix_ids)
        inputs_embeds[0, img_start : img_start + self.NUM_IMAGE_TOKENS, :] = image_features[0]

        seq_len = inputs_embeds.shape[1]
        attention_mask = np.ones((1, seq_len), dtype=np.int64)
        cur_pos = np.arange(seq_len, dtype=np.int64)[None, :]
        past: dict[str, np.ndarray] = {}
        for layer in range(self.NUM_LAYERS):
            past[f"past_key_values.{layer}.key"] = np.zeros((1, 3, 0, 64), dtype=np.float32)
            past[f"past_key_values.{layer}.value"] = np.zeros((1, 3, 0, 64), dtype=np.float32)

        generated_ids: list[int] = []
        cur_embeds = inputs_embeds
        budget = max_new_tokens or self.max_new_tokens
        for _ in range(budget):
            outputs = self._decoder.run(
                None,
                {
                    "inputs_embeds": cur_embeds,
                    "attention_mask": attention_mask,
                    "position_ids": cur_pos,
                    **past,
                },
            )
            next_id = int(np.argmax(outputs[0][0, -1, :]))
            if next_id in (self.EOS_TOKEN_ID, self.END_OF_UTTERANCE_ID):
                break
            generated_ids.append(next_id)
            for layer in range(self.NUM_LAYERS):
                past[f"past_key_values.{layer}.key"] = outputs[1 + 2 * layer]
                past[f"past_key_values.{layer}.value"] = outputs[2 + 2 * layer]
            cur_embeds = self._embed.run(
                ["inputs_embeds"],
                {"input_ids": np.asarray([[next_id]], dtype=np.int64)},
            )[0]
            total_len = attention_mask.shape[1] + 1
            attention_mask = np.ones((1, total_len), dtype=np.int64)
            cur_pos = np.asarray([[total_len - 1]], dtype=np.int64)

        return self._tokenizer.decode(generated_ids).strip()

    def describe(self, image_path: Path) -> CaptionResult:
        caption = self._generate(image_path, self.DEFAULT_PROMPT)
        return CaptionResult(caption=caption)

    def verify_query(self, image_path: Path, query: str) -> VLMVerificationResult:
        prompt = (
            f"Does this image show or answer: {query}? "
            "Start with Yes or No, then explain briefly."
        )
        answer = self._generate(image_path, prompt, max_new_tokens=40)
        lowered = answer.lower().lstrip()
        if lowered.startswith("yes"):
            matches = True
            confidence = 0.9
        elif lowered.startswith("no"):
            matches = False
            confidence = 0.1
        else:
            matches = "yes" in lowered and "no" not in lowered[:12]
            confidence = 0.65 if matches else 0.35
        return VLMVerificationResult(
            matches=matches,
            answer=answer,
            caption="",
            confidence=confidence,
        )
