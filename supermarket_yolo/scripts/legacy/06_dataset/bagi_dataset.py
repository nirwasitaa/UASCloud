"""Bagi dataset hasil anotasi menjadi train / val / test (format YOLO).

Input  : anotasi/images/*.jpg  dan  anotasi/labels/*.txt (nama sama)
Output : dataset/images/{train,val,test}  dan  dataset/labels/{train,val,test}

Mode:
  acak       : gambar diacak (cocok bila gambar independen satu sama lain)
  berurutan  : dibagi per blok berdasarkan urutan nama file. Pakai ini untuk frame
               dari video, agar frame yang berdekatan tidak tersebar ke train DAN val
               (mencegah kebocoran data / data leakage).
  kelompok   : dikelompokkan berdasarkan awalan nama sebelum underscore terakhir
               (mis. 'video1_00012.jpg' -> kelompok 'video1'); satu kelompok utuh
               masuk ke satu split.

Contoh:
    python bagi_dataset.py --mode kelompok
    python bagi_dataset.py --img anotasi/images --lbl anotasi/labels --tujuan dataset
"""
import argparse
import random
import shutil
from collections import defaultdict
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--img", default="anotasi/images")
ap.add_argument("--lbl", default="anotasi/labels")
ap.add_argument("--tujuan", default="dataset")
ap.add_argument("--train", type=float, default=0.75)
ap.add_argument("--val", type=float, default=0.15)          # sisanya = test
ap.add_argument("--mode", choices=["acak", "berurutan", "kelompok"], default="acak")
ap.add_argument("--seed", type=int, default=42)
args = ap.parse_args()

src_img, src_lbl, dst = Path(args.img), Path(args.lbl), Path(args.tujuan)
ekstensi = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
files = sorted(p for p in src_img.iterdir() if p.suffix.lower() in ekstensi)
if not files:
    raise SystemExit(f"Tidak ada gambar di {src_img}")
random.seed(args.seed)


def pilih_split(i: int, n: int) -> str:
    b_train = int(n * args.train)
    b_val = int(n * (args.train + args.val))
    return "train" if i < b_train else "val" if i < b_val else "test"


peta: dict[Path, str] = {}
if args.mode == "acak":
    acak = files[:]
    random.shuffle(acak)
    for i, p in enumerate(acak):
        peta[p] = pilih_split(i, len(acak))
elif args.mode == "berurutan":
    for i, p in enumerate(files):
        peta[p] = pilih_split(i, len(files))
else:  # kelompok
    grup = defaultdict(list)
    for p in files:
        grup[p.stem.rsplit("_", 1)[0]].append(p)
    nama_grup = sorted(grup)
    random.shuffle(nama_grup)
    total = len(files)
    target = {"train": total * args.train, "val": total * args.val,
              "test": total * (1 - args.train - args.val)}
    terisi = {"train": 0, "val": 0, "test": 0}
    # grup besar dahulu, tiap grup masuk ke split yang paling kekurangan gambar
    for g in sorted(nama_grup, key=lambda x: -len(grup[x])):
        split = max(terisi, key=lambda s: target[s] - terisi[s])
        for p in grup[g]:
            peta[p] = split
        terisi[split] += len(grup[g])
    print(f"{len(nama_grup)} kelompok terdeteksi.")

for p, s in peta.items():
    (dst / "images" / s).mkdir(parents=True, exist_ok=True)
    (dst / "labels" / s).mkdir(parents=True, exist_ok=True)
    shutil.copy(p, dst / "images" / s / p.name)
    lbl = src_lbl / f"{p.stem}.txt"
    if lbl.exists():
        shutil.copy(lbl, dst / "labels" / s / lbl.name)
    else:
        (dst / "labels" / s / f"{p.stem}.txt").touch()        # gambar latar: label kosong

jumlah = {s: sum(1 for v in peta.values() if v == s) for s in ("train", "val", "test")}
print("Pembagian:", jumlah, "| mode:", args.mode)
kosong = [s for s, n in jumlah.items() if n == 0 and (s != "test" or args.train + args.val < 1)]
if kosong:
    print(f"PERINGATAN: split kosong: {kosong}. Terlalu sedikit gambar/kelompok untuk rasio ini; "
          "tambah data atau ubah --train/--val.")
print(f"Dataset ada di {dst}/. Jangan lupa buat {dst}/data.yaml (lihat data.yaml.contoh).")
