"""Aplikasi web deteksi objek YOLO dengan Streamlit.

Mode: upload gambar (banyak file), foto kamera, dan kamera realtime (WebRTC).

Jalankan:
    pip install -r requirements.txt
    streamlit run app.py
Lalu buka http://localhost:8501

Model: isi 'Path model' di sidebar dengan yolo26n.pt (COCO) atau model Anda (mis. detektor_v1.pt).
"""
from collections import Counter

import av
import cv2
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image
from streamlit_webrtc import RTCConfiguration, VideoProcessorBase, webrtc_streamer
from ultralytics import YOLO

st.set_page_config(page_title="Detektor Objek YOLO", layout="wide")
st.title("Detektor Objek YOLO")

# ---------------------------------------------------------------- Sidebar
with st.sidebar:
    st.header("Pengaturan")
    path_model = st.text_input("Path model", "yolo26n.pt",
                               help="Isi 'detektor_v1.pt' atau 'best.pt' untuk model hasil training Anda.")
    conf = st.slider("Confidence threshold", 0.05, 0.95, 0.25, 0.05)
    iou = st.slider("IoU threshold", 0.1, 0.95, 0.70, 0.05)
    imgsz = st.select_slider("Ukuran gambar (imgsz)", [320, 416, 480, 640, 960, 1280], value=640)
    st.caption("imgsz lebih besar lebih akurat untuk objek kecil, tetapi lebih lambat.")


@st.cache_resource(show_spinner="Memuat model...")
def muat_model(path: str) -> YOLO:
    return YOLO(path)


try:
    model = muat_model(path_model)
except Exception as e:                      # path salah atau file rusak
    st.error(f"Gagal memuat model '{path_model}': {e}")
    st.stop()

st.sidebar.success(f"Model siap ({len(model.names)} kelas)")


# ---------------------------------------------------------------- Fungsi bantu
def deteksi(bgr: np.ndarray):
    """Jalankan YOLO pada gambar BGR. Mengembalikan (gambar anotasi BGR, hasil)."""
    r = model.predict(bgr, conf=conf, iou=iou, imgsz=imgsz, verbose=False)[0]
    return r.plot(), r


def tabel_deteksi(r) -> pd.DataFrame:
    baris = []
    for b in r.boxes:
        x1, y1, x2, y2 = (int(v) for v in b.xyxy[0])
        baris.append({"kelas": r.names[int(b.cls[0])],
                      "confidence": round(float(b.conf[0]), 3),
                      "x1": x1, "y1": y1, "x2": x2, "y2": y2})
    return pd.DataFrame(baris, columns=["kelas", "confidence", "x1", "y1", "x2", "y2"])


def tampilkan_hasil(bgr: np.ndarray, nama: str, kunci: str):
    anotasi, r = deteksi(bgr)
    kiri, kanan = st.columns(2)
    kiri.image(bgr, channels="BGR", caption="Asli", use_container_width=True)
    kanan.image(anotasi, channels="BGR", caption="Hasil deteksi", use_container_width=True)

    hitung = Counter(r.names[int(c)] for c in r.boxes.cls)
    if hitung:
        st.write("**Jumlah objek:** " + ", ".join(f"{k}: {v}" for k, v in hitung.items()))
        st.dataframe(tabel_deteksi(r), use_container_width=True)
    else:
        st.info("Tidak ada objek terdeteksi. Coba turunkan confidence threshold.")

    ok, png = cv2.imencode(".png", anotasi)
    if ok:
        st.download_button("Unduh gambar hasil", png.tobytes(),
                           file_name=f"deteksi_{nama}.png", mime="image/png",
                           key=f"unduh_{kunci}")


def pil_ke_bgr(img: Image.Image) -> np.ndarray:
    return cv2.cvtColor(np.array(img.convert("RGB")), cv2.COLOR_RGB2BGR)


# ---------------------------------------------------------------- Tab
tab_upload, tab_foto, tab_realtime = st.tabs(
    ["Upload gambar", "Foto kamera", "Kamera realtime"])

# 1) Upload gambar (bisa banyak file)
with tab_upload:
    files = st.file_uploader("Pilih satu atau beberapa gambar",
                             type=["jpg", "jpeg", "png", "bmp", "webp"],
                             accept_multiple_files=True)
    for i, f in enumerate(files or []):
        st.subheader(f.name)
        tampilkan_hasil(pil_ke_bgr(Image.open(f)), f.name.rsplit(".", 1)[0], f"up{i}")
        st.divider()

# 2) Ambil satu foto dari kamera browser
with tab_foto:
    foto = st.camera_input("Arahkan kamera lalu klik 'Take photo'")
    if foto is not None:
        tampilkan_hasil(pil_ke_bgr(Image.open(foto)), "kamera", "foto")


# 3) Kamera realtime (WebRTC)
class ProsesYOLO(VideoProcessorBase):
    """Dijalankan di thread terpisah untuk setiap frame kamera."""

    def __init__(self):
        self.model = None
        self.conf, self.iou, self.imgsz = 0.25, 0.7, 480

    def recv(self, frame: av.VideoFrame) -> av.VideoFrame:
        img = frame.to_ndarray(format="bgr24")
        if self.model is not None:
            r = self.model.predict(img, conf=self.conf, iou=self.iou,
                                   imgsz=self.imgsz, verbose=False)[0]
            img = r.plot()
        return av.VideoFrame.from_ndarray(img, format="bgr24")


with tab_realtime:
    st.write("Klik **START**, lalu izinkan akses kamera di browser. "
             "Untuk kelancaran, gunakan model kecil (n atau s) dan `imgsz` 320-480.")
    ctx = webrtc_streamer(
        key="yolo-realtime",
        video_processor_factory=ProsesYOLO,
        rtc_configuration=RTCConfiguration(
            {"iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]}),
        media_stream_constraints={"video": {"width": 640}, "audio": False},
        async_processing=True,
    )
    # Kirim pengaturan terbaru dari sidebar ke thread pemroses
    if ctx.video_processor:
        ctx.video_processor.model = model
        ctx.video_processor.conf = conf
        ctx.video_processor.iou = iou
        ctx.video_processor.imgsz = min(imgsz, 640)
