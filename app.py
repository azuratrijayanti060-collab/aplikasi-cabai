import streamlit as st
from pathlib import Path
from PIL import Image
from ultralytics import YOLO

BASE_DIR = Path(__file__).parent
MODEL_PATH = BASE_DIR / "yolov8n-cls.pt"

@st.cache_resource
def load_model():
    return YOLO(str(MODEL_PATH))

model = load_model()

CLASS_NAMES = ["Daun Cabai Sehat", "Daun Keriting", "Mosaik Daun Cabai", "Tungau Daun Cabai"]

st.title("Klasifikasi Penyakit Daun Cabai")

uploaded = st.file_uploader("Upload foto daun cabai", type=["jpg", "jpeg", "png"])
if uploaded is not None:
    img = Image.open(uploaded).convert("RGB")
    st.image(img, caption="Foto yang diupload", use_container_width=True)
    if st.button("Prediksi"):
        results = model.predict(img, verbose=False)
        probs = results[0].probs.data.tolist()
        idx = max(range(len(probs)), key=lambda i: probs[i])
        st.success(f"Hasil: {CLASS_NAMES[idx]} - {probs[idx]*100:.2f}%")
