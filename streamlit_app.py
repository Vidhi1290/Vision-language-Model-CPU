import streamlit as st
from PIL import Image
from dotenv import load_dotenv
from typing import Optional

from src.vlm import VLMConfig, VisionLanguageModel

# Load environment (e.g., HUGGING_FACE_HUB_TOKEN)
load_dotenv()

st.set_page_config(page_title="BLIP/BLIP-2 VLM (CPU)", layout="centered")

# ---- Sidebar controls ----
st.sidebar.title("Settings")

task = st.sidebar.radio(
    "Task",
    options=["caption", "vqa"],
    index=0,
    help="Image captioning or Visual Question Answering",
)

model_name = st.sidebar.text_input(
    "Model name (optional)",
    value="",
    placeholder="e.g., Salesforce/blip-vqa-base",
    help="Hugging Face model id. Leave blank for defaults.",
)

max_new_tokens = st.sidebar.slider(
    "max_new_tokens",
    min_value=8,
    max_value=256,
    value=64,
    step=1,
)

question = st.sidebar.text_input(
    "Question (for VQA)",
    value="What is in the image?",
)

st.title("BLIP / BLIP-2 Vision-Language (CPU)")
st.caption("Pretrained BLIP for captioning and BLIP-2 for VQA using Transformers. Runs on CPU by default.")

# ---- Caching model creation ----
@st.cache_resource(show_spinner=True)
def get_predictor(task: str, model_name: str, max_new_tokens: int) -> VisionLanguageModel:
    cfg = VLMConfig(
        task=task,
        model_name=model_name or None,
        device="cpu",
        max_new_tokens=max_new_tokens,
    )
    return VisionLanguageModel(cfg)

# ---- Main UI ----
img_file = st.file_uploader("Upload an image", type=["png", "jpg", "jpeg", "webp"])

col1, col2 = st.columns([1, 1])
run_clicked = col1.button("Run")
clear_cache = col2.button("Clear model cache")

if clear_cache:
    get_predictor.clear()
    st.success("Cleared cached models.")

if img_file is not None:
    try:
        image = Image.open(img_file).convert("RGB")
        st.image(image, caption="Input image", use_column_width=True)
    except Exception as e:
        st.error(f"Failed to read image: {e}")
        image = None
else:
    image = None

if run_clicked:
    if image is None:
        st.warning("Please upload an image.")
    else:
        with st.spinner("Running inference on CPU... This may take a while for large models."):
            predictor = get_predictor(task, model_name, max_new_tokens)
            prompt: Optional[str] = question if task == "vqa" else None
            try:
                output = predictor.generate(image, prompt=prompt)
            except Exception as e:
                st.error(f"Inference failed: {e}")
            else:
                st.subheader("Output")
                st.write(output)

st.markdown("---")
st.markdown(
    """
    Tips:
    - For faster VQA on CPU, try `Salesforce/blip-vqa-base` or `Salesforce/blip2-opt-2.7b`.
    - Defaults: caption -> `Salesforce/blip-image-captioning-base`, VQA -> `Salesforce/blip2-flan-t5-xl` (heavy).
    - You can run Streamlit on LAN: `streamlit run streamlit_app.py --server.address 0.0.0.0 --server.port 7860`.
    """
)
