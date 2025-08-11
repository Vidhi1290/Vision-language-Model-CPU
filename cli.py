#!/usr/bin/env python3
import argparse
import os
from dotenv import load_dotenv

from src.vlm import VLMConfig, VisionLanguageModel, load_image

load_dotenv()  # loads variables from .env if present

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Vision-Language inference using pretrained BLIP/BLIP-2 (CPU-friendly)",
    )
    p.add_argument("image", help="Path or URL to an image")
    p.add_argument("--task", choices=["caption", "vqa"], default="caption", help="Task type")
    p.add_argument("--question", type=str, default=None, help="Question for VQA task")
    p.add_argument(
        "--model",
        type=str,
        default=None,
        help=(
            "Model name or path. Defaults: caption -> Salesforce/blip-image-captioning-base; "
            "vqa -> Salesforce/blip2-flan-t5-base"
        ),
    )
    p.add_argument("--device", type=str, default="cpu", help="cpu or cuda")
    p.add_argument("--max-new-tokens", type=int, default=64)
    return p


def main():
    args = build_parser().parse_args()

    cfg = VLMConfig(
        task=args.task,
        model_name=args.model,
        device=args.device,
        max_new_tokens=args.max_new_tokens,
    )
    vlm = VisionLanguageModel(cfg)

    image = load_image(args.image)
    text = vlm.generate(image, prompt=args.question)
    print(text)


if __name__ == "__main__":
    main()
