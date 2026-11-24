"""Ukur kecepatan inference (ms per gambar dan FPS) pada perangkat Anda.

Contoh:
    python uji_kecepatan.py --model model_final/detektor_v1.pt --sumber dataset/images/test --imgsz 960
Jalankan di perangkat tujuan (laptop, Jetson, server) agar angkanya relevan.
"""
import argparse
import time
from pathlib import Path

from ultralytics import YOLO

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--sumber", required=True, help="folder gambar")
ap.add_argument("--imgsz", type=int, default=640)
ap.add_argument("--jumlah", type=int, default=50)
args = ap.parse_args()

files = sorted(p for p in Path(args.sumber).iterdir()
               if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"})[: args.jumlah]
if not files:
    raise SystemExit(f"Tidak ada gambar di {args.sumber}")

model = YOLO(args.model)
model.predict(files[0], imgsz=args.imgsz, verbose=False)          # pemanasan
t0 = time.time()
for f in files:
    model.predict(f, imgsz=args.imgsz, verbose=False)
ms = (time.time() - t0) / len(files) * 1000
print(f"{ms:.1f} ms per gambar  ({1000 / ms:.1f} FPS) pada {len(files)} gambar, imgsz={args.imgsz}")
