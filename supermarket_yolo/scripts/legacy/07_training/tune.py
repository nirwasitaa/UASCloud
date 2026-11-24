"""Hyperparameter tuning otomatis (evolusioner) dari Ultralytics.

MAHAL (ratusan iterasi). Jalankan hanya setelah data bersih dan baseline kuat;
hasilnya biasanya perbaikan kecil.

Contoh:
    python tune.py --data /content/dataset/data.yaml --iterations 100 --epochs 30
Hasil terbaik: runs/detect/tune/best_hyperparameters.yaml
Gunakan pada training:  model.train(cfg=".../best_hyperparameters.yaml", ...)
"""
import argparse

from ultralytics import YOLO

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="yolo26s.pt")
ap.add_argument("--data", required=True)
ap.add_argument("--epochs", type=int, default=30)
ap.add_argument("--iterations", type=int, default=100)
ap.add_argument("--imgsz", type=int, default=640)
args = ap.parse_args()

YOLO(args.model).tune(data=args.data, epochs=args.epochs, iterations=args.iterations,
                      imgsz=args.imgsz, plots=False, save=False, val=False)
