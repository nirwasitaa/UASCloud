"""Tahap 0 - cek apakah semua library terpasang dan GPU terdeteksi.

Jalankan:  python 00_cek_instalasi.py
"""
import importlib


def versi(nama):
    try:
        m = importlib.import_module(nama)
        return getattr(m, "__version__", "terpasang")
    except Exception as e:  # noqa: BLE001
        return f"TIDAK TERPASANG ({type(e).__name__})"


for pustaka in ["cv2", "numpy", "matplotlib", "pandas", "torch", "torchvision",
                "ultralytics", "streamlit", "streamlit_webrtc"]:
    print(f"{pustaka:18s}: {versi(pustaka)}")

try:
    import torch
    print("\nGPU CUDA tersedia :", torch.cuda.is_available())
    if torch.cuda.is_available():
        print("Nama GPU          :", torch.cuda.get_device_name(0))
    else:
        print("Training YOLO di CPU sangat lambat; gunakan Google Colab (GPU T4).")
except ImportError:
    print("\nPyTorch belum terpasang (diperlukan mulai Tahap 4).")
