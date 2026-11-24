"""Ringkas semua percobaan (folder run) menjadi satu tabel perbandingan.

Membaca results.csv di setiap folder run dan mengambil epoch dengan mAP50-95 terbaik.

Contoh:
    python ringkas_percobaan.py --runs runs/detect
Keluaran: tabel di layar + file ringkasan_percobaan.csv
"""
import argparse
from pathlib import Path

import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--runs", default="runs/detect")
ap.add_argument("--keluar", default="ringkasan_percobaan.csv")
args = ap.parse_args()

KOLOM = {
    "metrics/precision(B)": "precision",
    "metrics/recall(B)": "recall",
    "metrics/mAP50(B)": "mAP50",
    "metrics/mAP50-95(B)": "mAP50-95",
}

baris = []
for csv in sorted(Path(args.runs).glob("*/results.csv")):
    df = pd.read_csv(csv)
    df.columns = [c.strip() for c in df.columns]
    if "metrics/mAP50-95(B)" not in df.columns:
        continue
    terbaik = df.loc[df["metrics/mAP50-95(B)"].idxmax()]
    item = {"percobaan": csv.parent.name, "epoch_terbaik": int(terbaik["epoch"]),
            "total_epoch": int(df["epoch"].max())}
    for asli, baru in KOLOM.items():
        item[baru] = round(float(terbaik[asli]), 4)
    baris.append(item)

if not baris:
    raise SystemExit(f"Tidak ada results.csv di {args.runs}/*/")

hasil = pd.DataFrame(baris).sort_values("mAP50-95", ascending=False)
print(hasil.to_string(index=False))
hasil.to_csv(args.keluar, index=False)
print(f"\nTersimpan: {args.keluar}")
