<<<<<<< HEAD
# vlm-cpu
Run pretrained BLIP for image captioning and BLIP-2 for visual question answering entirely on CPU. Simple Streamlit app and CLI. Works offline with Hugging Face models, supports local images/URLs, and caches models for faster reuse.
=======
# Vision-Language Model (CPU) using Pretrained Models

This repo provides a minimal, CPU-friendly Vision-Language setup using pretrained models from Hugging Face:

- BLIP (captioning): `Salesforce/blip-image-captioning-base`
- BLIP-2 (VQA): default `Salesforce/blip2-flan-t5-xl` (heavy on CPU; consider lighter options below)

Includes:
- CLI for captioning and VQA: `cli.py`
- Simple web UI with Streamlit: `streamlit_app.py`
- Reusable loader: `src/vlm/model_loader.py`

## Setup

1) Create and activate a venv (recommended)

```bash
python3 -m venv .venv
source .venv/bin/activate
```

2) Install dependencies

```bash
pip install -r requirements.txt
# Then install PyTorch for your platform (CPU):
# macOS & Linux CPU wheels:
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu
```

## Usage

### CLI: Image Captioning

```bash
python cli.py /path/to/image.jpg --task caption
# Optional: choose a different model
# python cli.py /path/to/image.jpg --task caption --model Salesforce/blip-image-captioning-large
```

### CLI: Visual Question Answering (VQA)

```bash
python cli.py /path/to/image.jpg --task vqa --question "What is the person holding?"
# Optional: choose a different model
# python cli.py /path/to/image.jpg --task vqa --model Salesforce/blip2-flan-t5-xl
```

### Web UI (Streamlit)

```bash
# Basic
streamlit run streamlit_app.py

# Recommended for LAN/public access
streamlit run streamlit_app.py --server.address 0.0.0.0 --server.port 7860
```

## Code Structure

- `src/vlm/model_loader.py`: Defines `VLMConfig` and `VisionLanguageModel`.
- `cli.py`: Command-line interface to run captioning/VQA.
- `streamlit_app.py`: Streamlit interface for browser-based usage.

## Notes

- Defaults are CPU-friendly. You can set `--device cuda` in `cli.py` if you have a CUDA GPU.
- For URL images, pass the URL directly to `cli.py` instead of a file path.
- If you need larger or different models, set `--model` to any compatible Hugging Face ID.
- For faster CPU VQA, try `Salesforce/blip-vqa-base` or `Salesforce/blip2-opt-2.7b` instead of the default XL.

## Extend

- Swap in other VLMs (e.g., LLaVA, Florence-2) by creating another loader in `src/vlm/`.
- Add batching, caching, or quantization (e.g., `bitsandbytes` for GPU) if needed.
>>>>>>> 523a7d9 (Initial commit: CPU-only VLM with Streamlit UI)
