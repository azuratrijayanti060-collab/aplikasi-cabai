
import streamlit as st
from ultralytics import YOLO
from PIL import Image
from pathlib import Path

# Konfigurasi halaman
st.set_page_config(
    page_title="Klasifikasi Daun Cabai",
    page_icon="🌶️",
    layout="centered"
)

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = (
    BASE_DIR
    / "runs"
    / "classify"
    / "runs"
    / "classify"
    / "klasifikasi_daun_cabai"
    / "weights"
    / "best.pt"
)

@st.cache_resource
def load_model():
    return YOLO(str(MODEL_PATH))

st.title("🌶️ Klasifikasi Penyakit Daun Cabai")
st.write(
    "Unggah gambar daun cabai untuk mengetahui "
    "hasil klasifikasinya menggunakan YOLOv8."
)

if not MODEL_PATH.exists():
    st.error("File model best.pt tidak ditemukan.")
else:
    model = load_model()

    uploaded_file = st.file_uploader(
        "Pilih gambar daun cabai",
        type=["jpg", "jpeg", "png"]
    )

    if uploaded_file is not None:
        image = Image.open(uploaded_file).convert("RGB")

        st.image(
            image,
            caption="Gambar yang diunggah",
            use_container_width=True
        )

        if st.button("Klasifikasikan Gambar"):
            with st.spinner("Sedang melakukan klasifikasi..."):
                results = model.predict(
                    image,
                    imgsz=224,
                    device="cpu",
                    verbose=False
                )

                result = results[0]
                class_id = int(result.probs.top1)
                confidence = float(result.probs.top1conf)
                class_name = result.names[class_id]

            st.success("Klasifikasi berhasil!")

            st.subheader("Hasil Prediksi")
            st.write(f"**Kelas:** {class_name}")
            st.write(
                f"**Confidence:** {confidence * 100:.2f}%"
            )
