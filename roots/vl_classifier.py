"""Generation wrapper for ROOTS-VL分类器."""

from __future__ import annotations

from collections.abc import Collection
from pathlib import Path

import torch
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor

from .config import VLConfig


class ROOTSVLClassifier:
    """Load and run the local vision-language classifier for final recognition."""

    def __init__(
        self,
        checkpoint_dir: str | Path,
        config: VLConfig,
        device: str,
    ) -> None:
        self.checkpoint_dir = Path(checkpoint_dir)
        self.config = config
        self.device = torch.device(device)
        if not self.checkpoint_dir.is_dir():
            raise FileNotFoundError(
                f"ROOTS-VL分类器 weight directory not found: {self.checkpoint_dir}"
            )
        dtype = torch.bfloat16 if self.device.type == "cuda" else torch.float32
        # The public runtime accepts data files only; executing model-repository
        # Python would cross the local-model trust boundary.
        # 公开运行时只读取模型数据，不执行模型仓库中的自定义 Python。
        self.processor = AutoProcessor.from_pretrained(
            self.checkpoint_dir,
            trust_remote_code=False,
            fix_mistral_regex=True,
            local_files_only=True,
        )
        self.model = AutoModelForImageTextToText.from_pretrained(
            self.checkpoint_dir,
            dtype=dtype,
            device_map=None,
            trust_remote_code=False,
            local_files_only=True,
        )
        self.model.to(self.device).eval()
        self.model.generation_config.do_sample = False
        self.model.generation_config.temperature = None
        self.model.generation_config.top_p = None
        self.model.generation_config.top_k = None

    @torch.inference_mode()
    def predict(self, image: Image.Image, prompt: str) -> str:
        """Generate the model response for an image and retrieved corpus prompt."""

        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": image.convert("RGB")},
                    {"type": "text", "text": prompt},
                ],
            }
        ]
        chat_text = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = self.processor(
            text=[chat_text],
            images=[image.convert("RGB")],
            return_tensors="pt",
            padding=True,
        ).to(self.device)
        generated = self.model.generate(
            **inputs,
            max_new_tokens=self.config.max_new_tokens,
            num_beams=self.config.num_beams,
            do_sample=False,
        )
        response_ids = generated[:, inputs["input_ids"].shape[1] :]
        responses = self.processor.batch_decode(
            response_ids, skip_special_tokens=True
        )
        return responses[0].strip() if responses else ""

    @staticmethod
    def parse_class_name(response: str, class_names: Collection[str]) -> str | None:
        """Extract a known class name from a model response, if present."""

        normalized = response.strip()
        known = set(class_names)
        if normalized in known:
            return normalized

        matches = [
            (normalized.find(name), -len(name), name)
            for name in known
            if name and name in normalized
        ]
        if not matches:
            return None
        return min(matches)[2]
