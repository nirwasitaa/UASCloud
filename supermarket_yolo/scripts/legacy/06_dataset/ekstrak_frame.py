"""Ekstrak frame dari video untuk bahan dataset (satu frame tiap N frame).

Contoh:
    python ekstrak_frame.py --video rekaman.mp4 --setiap 15 --keluar mentah
"""
import argparse
from pathlib import Path

import cv2

ap = argparse.ArgumentParser()
ap.add_argument("--video", required=True)
ap.add_argument("--setiap", type=int, default=15, help="ambil 1 frame tiap N frame")
ap.add_argument("--keluar", default="mentah")
ap.add_argument("--awalan", default=None, help="awalan nama file (default: nama video)")
args = ap.parse_args()

keluar = Path(args.keluar)
keluar.mkdir(parents=True, exist_ok=True)
awalan = args.awalan or Path(args.video).stem

cap = cv2.VideoCapture(args.video)
if not cap.isOpened():
    raise SystemExit(f"Tidak bisa membuka video: {args.video}")

i = simpan = 0
while True:
    ok, frame = cap.read()
    if not ok:
        break
    if i % args.setiap == 0:
        cv2.imwrite(str(keluar / f"{awalan}_{simpan:05d}.jpg"), frame)
        simpan += 1
    i += 1
cap.release()
print(f"Selesai: {simpan} frame dari {i} frame tersimpan di {keluar}/")
