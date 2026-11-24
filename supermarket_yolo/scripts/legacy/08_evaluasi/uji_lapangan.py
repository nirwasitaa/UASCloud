"""Uji lapangan: jalankan model final pada gambar BARU (belum pernah dilihat model),
simpan hasil beranotasi untuk diperiksa manual.

Contoh:
    python uji_lapangan.py --model model_final/detektor_v1.pt --sumber uji_lapangan --imgsz 960
Periksa folder hasil_uji/ lalu hitung manual: benar, terlewat, salah deteksi.
"""
import argparse
from collections import Counter
from pathlib import Path

import cv2
from ultralytics import YOLO

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--sumber", required=True, help="folder gambar uji lapangan")
ap.add_argument("--keluar", default="hasil_uji")
ap.add_argument("--conf", type=float, default=0.25)
ap.add_argument("--imgsz", type=int, default=640)
args = ap.parse_args()

model = YOLO(args.model)
keluar = Path(args.keluar)
keluar.mkdir(exist_ok=True)

files = sorted(p for p in Path(args.sumber).iterdir()
               if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"})
if not files:
    raise SystemExit(f"Tidak ada gambar di {args.sumber}")

tanpa_deteksi = 0
total = Counter()
for f in files:
    r = model.predict(f, conf=args.conf, imgsz=args.imgsz, verbose=False)[0]
    tanpa_deteksi += len(r.boxes) == 0
    total.update(r.names[int(c)] for c in r.boxes.cls)
    cv2.imwrite(str(keluar / f.name), r.plot())

print(f"{len(files)} gambar diproses. Tanpa deteksi sama sekali: {tanpa_deteksi}")
print("Total deteksi per kelas:", dict(total))
print(f"Periksa visual di {keluar}/ dan hitung manual benar / terlewat / salah deteksi.")
