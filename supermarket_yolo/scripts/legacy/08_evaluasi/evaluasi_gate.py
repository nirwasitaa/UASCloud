"""Evaluasi final pada set TEST + keputusan LULUS / BELUM LULUS.

Model disalin ke model_final/<nama>.pt (beserta <nama>.json) HANYA bila seluruh kriteria
terpenuhi. Jalankan SEKALI pada model terbaik, setelah semua iterasi selesai.

Contoh:
    python evaluasi_gate.py --run runs/detect/s_960 --data dataset/data.yaml --imgsz 960 \
        --nama detektor_v1 --precision 0.80 --recall 0.80 --map50 0.85 --map50-95 0.60
"""
import argparse
import datetime
import json
import shutil
from pathlib import Path

import ultralytics
from ultralytics import YOLO

ap = argparse.ArgumentParser()
ap.add_argument("--run", required=True, help="folder run terbaik (berisi weights/best.pt)")
ap.add_argument("--data", required=True)
ap.add_argument("--imgsz", type=int, default=640, help="samakan dengan saat training")
ap.add_argument("--nama", default="detektor_v1")
ap.add_argument("--keluar", default="model_final")
ap.add_argument("--split", default="test")
ap.add_argument("--precision", type=float, default=0.80)
ap.add_argument("--recall", type=float, default=0.80)
ap.add_argument("--map50", type=float, default=0.85)
ap.add_argument("--map50-95", dest="map50_95", type=float, default=0.60)
ap.add_argument("--min-per-kelas", type=float, default=0.40, help="mAP50-95 minimal tiap kelas")
args = ap.parse_args()

target = {"precision": args.precision, "recall": args.recall,
          "map50": args.map50, "map50_95": args.map50_95}

bobot = Path(args.run) / "weights" / "best.pt"
if not bobot.exists():
    raise SystemExit(f"Tidak ditemukan: {bobot}")

model = YOLO(bobot)
m = model.val(data=args.data, split=args.split, imgsz=args.imgsz)

hasil = {"precision": float(m.box.mp), "recall": float(m.box.mr),
         "map50": float(m.box.map50), "map50_95": float(m.box.map)}
per_kelas = {model.names[int(i)]: float(m.box.maps[int(i)]) for i in m.box.ap_class_index}

print("\nMetrik", args.split, ":", {k: round(v, 3) for k, v in hasil.items()})
print("mAP50-95 per kelas:", {k: round(v, 3) for k, v in per_kelas.items()})

gagal = [f"{k}: {hasil[k]:.3f} < {t}" for k, t in target.items() if hasil[k] < t]
gagal += [f"kelas {k}: {v:.3f} < {args.min_per_kelas}" for k, v in per_kelas.items()
          if v < args.min_per_kelas]

if gagal:
    print("\nBELUM LULUS. Kembali ke diagnosis dan iterasi perbaikan. Penyebab:")
    for g in gagal:
        print(" -", g)
    print("Catatan: jangan menyetel ulang berdasarkan set test; tambah data lalu pakai set test yang segar.")
    raise SystemExit(1)

out = Path(args.keluar)
out.mkdir(parents=True, exist_ok=True)
shutil.copy(bobot, out / f"{args.nama}.pt")
meta = {
    "nama": args.nama,
    "tanggal": datetime.date.today().isoformat(),
    "run_asal": str(args.run),
    "ultralytics": ultralytics.__version__,
    "imgsz": args.imgsz,
    "kelas": model.names,
    "metrik_" + args.split: hasil,
    "map50_95_per_kelas": per_kelas,
    "target": target,
}
(out / f"{args.nama}.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False))
print(f"\nLULUS. Model siap pakai: {out / (args.nama + '.pt')}")
