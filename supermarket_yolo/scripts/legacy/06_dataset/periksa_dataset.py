"""Periksa dataset YOLO: label hilang, format salah, kelas tidak valid, koordinat di luar 0-1,
dan hitung sebaran objek per kelas di tiap split.

Contoh:
    python periksa_dataset.py --root dataset
(daftar kelas dibaca dari dataset/data.yaml)
"""
import argparse
from collections import Counter
from pathlib import Path

import yaml

ap = argparse.ArgumentParser()
ap.add_argument("--root", default="dataset")
args = ap.parse_args()

root = Path(args.root)
cfg = yaml.safe_load((root / "data.yaml").read_text())
names = cfg["names"]
if isinstance(names, list):
    names = dict(enumerate(names))
jumlah_kelas = len(names)
print("Kelas:", names)

ada_masalah = False
for split in ("train", "val", "test"):
    img_dir, lbl_dir = root / "images" / split, root / "labels" / split
    if not img_dir.exists():
        continue
    hitung, masalah = Counter(), []
    gambar = [p for p in img_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}]
    kosong = 0
    for img in gambar:
        lbl = lbl_dir / f"{img.stem}.txt"
        if not lbl.exists():
            masalah.append(f"label hilang: {img.name}")
            continue
        baris_label = [b for b in lbl.read_text().splitlines() if b.strip()]
        kosong += not baris_label
        for no, baris in enumerate(baris_label, 1):
            p = baris.split()
            if len(p) != 5:
                masalah.append(f"{lbl.name}:{no} format salah (harus 5 kolom)")
                continue
            try:
                k = int(p[0])
                v = [float(x) for x in p[1:]]
            except ValueError:
                masalah.append(f"{lbl.name}:{no} bukan angka")
                continue
            if not 0 <= k < jumlah_kelas:
                masalah.append(f"{lbl.name}:{no} id kelas {k} tidak ada di data.yaml")
            if any(not 0 <= x <= 1 for x in v):
                masalah.append(f"{lbl.name}:{no} koordinat di luar 0-1 (belum dinormalisasi?)")
            hitung[k] += 1
    per_kelas = {names.get(k, k): hitung[k] for k in sorted(hitung)}
    print(f"\n[{split}] gambar={len(gambar)} (gambar latar/tanpa objek={kosong})")
    print(f"  objek per kelas: {per_kelas}")
    belum = [names[k] for k in names if hitung[k] == 0]
    if belum:
        print(f"  PERINGATAN: kelas tanpa objek di split ini: {belum}")
    if masalah:
        ada_masalah = True
        print(f"  MASALAH ({len(masalah)}), 10 pertama:")
        for m in masalah[:10]:
            print("   -", m)
    else:
        print("  masalah: tidak ada")

print("\nHASIL:", "ADA MASALAH, perbaiki dulu sebelum training." if ada_masalah else "dataset lolos pemeriksaan dasar.")
raise SystemExit(1 if ada_masalah else 0)
