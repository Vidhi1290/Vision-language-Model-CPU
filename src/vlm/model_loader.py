import os
from dataclasses import dataclass
from typing import Optional, Literal

import torch
from transformers import (
    BlipForConditionalGeneration,
    BlipProcessor,
    Blip2Processor,
    Blip2ForConditionalGeneration,
)
from PIL import Image


TaskType = Literal["caption", "vqa"]


@dataclass
class VLMConfig:
    task: TaskType = "caption"
    # Models: caption -> 'Salesforce/blip-image-captioning-base'
    #         vqa     -> 'Salesforce/blip2-flan-t5-xl'
    model_name: Optional[str] = None
    device: str = "cpu"  # 'cpu' or 'cuda'
    torch_dtype: str = "float32"  # 'float32' or 'float16' (float16 not recommended on pure CPU)
    max_new_tokens: int = 64


class VisionLanguageModel:
    def __init__(self, cfg: VLMConfig):
        self.cfg = cfg
        self.device = torch.device(cfg.device)

        if self.cfg.task == "caption":
            model_name = cfg.model_name or "Salesforce/blip-image-captioning-base"
            self.processor = BlipProcessor.from_pretrained(model_name)
            self.model = BlipForConditionalGeneration.from_pretrained(
                model_name,
                use_safetensors=True,
            )
        elif self.cfg.task == "vqa":
            model_name = cfg.model_name or "Salesforce/blip2-flan-t5-xl"
            self.processor = Blip2Processor.from_pretrained(model_name)
            self.model = Blip2ForConditionalGeneration.from_pretrained(
                model_name,
                use_safetensors=True,
            )
        else:
            raise ValueError(f"Unsupported task: {self.cfg.task}")

        dtype = torch.float16 if self.cfg.torch_dtype == "float16" and torch.cuda.is_available() else torch.float32
        self.model = self.model.to(self.device, dtype=dtype)
        self.model.eval()

    @torch.inference_mode()
    def generate(self, image: Image.Image, prompt: Optional[str] = None) -> str:
        if self.cfg.task == "caption":
            inputs = self.processor(images=image, return_tensors="pt").to(self.device)
            out = self.model.generate(**inputs, max_new_tokens=self.cfg.max_new_tokens)
            return self.processor.decode(out[0], skip_special_tokens=True)
        else:  # VQA
            question = prompt or "What is in the image?"
            inputs = self.processor(images=image, text=question, return_tensors="pt").to(self.device)
            out = self.model.generate(**inputs, max_new_tokens=self.cfg.max_new_tokens)
            return self.processor.batch_decode(out, skip_special_tokens=True)[0]


def load_image(image_path_or_url: str) -> Image.Image:
    if image_path_or_url.startswith("http://") or image_path_or_url.startswith("https://"):
        # Lazy import to avoid hard dependency if user doesn't use URLs
        import requests
        from io import BytesIO

        resp = requests.get(image_path_or_url, timeout=20)
        resp.raise_for_status()
        return Image.open(BytesIO(resp.content)).convert("RGB")
    else:
        return Image.open(image_path_or_url).convert("RGB")
