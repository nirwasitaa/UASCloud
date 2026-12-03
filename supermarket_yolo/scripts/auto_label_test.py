
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
from collections import Counter
import csv
import re
import yaml

from ultralytics import YOLO

# ============================================
# 1. KONFIGURASI PROJECT
# ============================================

ROOT = Path(__file__).resolve().parent.parent

IMAGE_DIR = ROOT / "dataset/raw/test_01"

MODEL_PATH = (
    ROOT / "runs/uas/m1_seed42/weights/best.pt"
)

OUTPUT_DIR = ROOT / "outputs/prelabel_test"

OUTPUT_ZIP = OUTPUT_DIR / "test_01_cvat_prelabel.zip"
OUTPUT_CSV = OUTPUT_DIR / "ringkasan_prelabel.csv"

EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}

CLASSES = {
    0: "kotak_biskuit",
    1: "kemasan_snack",
    2: "minuman_kemasan",
    3: "cokelat",
    4: "permen",
}

CONFIDENCE = 0.10
IMAGE_SIZE = 640


# ============================================
# 2. VALIDASI FILE
# ============================================

if not IMAGE_DIR.exists():
    raise FileNotFoundError(
        f"Folder foto tidak ditemukan: {IMAGE_DIR}"
    )

if not MODEL_PATH.exists():
    raise FileNotFoundError(
        f"Model tidak ditemukan: {MODEL_PATH}"
    )

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

if OUTPUT_ZIP.exists():
    raise FileExistsError(
        f"ZIP hasil sudah ada: {OUTPUT_ZIP}\n"
        "Pindahkan atau ganti nama ZIP lama dahulu."
    )

images = sorted(
    [
        p for p in IMAGE_DIR.rglob("*")
        if p.is_file()
        and p.suffix.lower() in EXTENSIONS
        and not p.name.startswith("._")
    ],
    key=lambda p: [
        int(s) if s.isdigit() else s.lower()
        for s in re.split(r"(\d+)", p.name)
    ]
)

if not images:
    raise ValueError("Folder test_01 belum berisi foto.")

stems = [p.stem for p in images]

if len(stems) != len(set(stems)):
    raise ValueError(
        "Ada nama dasar foto duplikat. "
        "Ubah namanya agar setiap foto unik."
    )

print("\n=== AUTOMATIC PRE-LABELING TEST ===")
print("Jumlah foto:", len(images))

if len(images) < 150:
    print(
        "PERINGATAN: Jumlah foto masih "
        "kurang dari 150."
    )

model = YOLO(str(MODEL_PATH))

model_names = {
    int(k): v for k, v in model.names.items()
}

if model_names != CLASSES:
    raise ValueError(
        "Urutan kelas model tidak cocok "
        "dengan lima kelas proyek.\n"
        f"Model: {model_names}"
    )

print("Model berhasil dimuat.")
print("Kelas:", model_names)


summary = []
class_counts = Counter()
total_boxes = 0
empty_images = 0

with ZipFile(
    OUTPUT_ZIP, "w", ZIP_DEFLATED
) as archive:

    config = {
        "path": ".",
        "train": "train.txt",
        "names": CLASSES,
    }

    archive.writestr(
        "data.yaml",
        yaml.safe_dump(
            config, sort_keys=False, allow_unicode=True
        )
    )

    train_lines = []

    for i, image in enumerate(images, start=1):

        print(
            f"[{i}/{len(images)}] "
            f"Memproses {image.name}"
        )

        result = model.predict(
            source=str(image),
            conf=CONFIDENCE,
            imgsz=IMAGE_SIZE,
            device="cpu",
            verbose=False,
        )[0]

        label_lines = []

        for box in result.boxes:

            class_id = int(box.cls.item())

            x, y, w, h = (
                box.xywhn[0].cpu().tolist()
            )

            label_lines.append(
                f"{class_id} "
                f"{x:.6f} {y:.6f} "
                f"{w:.6f} {h:.6f}"
            )

            class_counts[class_id] += 1

        # Label kosong tetap dibuat.
        if not label_lines:
            empty_images += 1

        total_boxes += len(label_lines)

        # Nama anotasi mengikuti nama foto.
        archive.writestr(
            f"labels/train/{image.stem}.txt",
            "\n".join(label_lines)
            + ("\n" if label_lines else "")
        )

        # Sertakan gambar agar struktur ZIP
        # sesuai format dataset YOLO CVAT.
        archive.write(
            image,
            arcname=f"images/train/{image.name}"
        )

        train_lines.append(
            f"images/train/{image.name}"
        )

        summary.append({
            "filename": image.name,
            "predicted_boxes": len(label_lines),
            "requires_manual_review": "YES",
        })

    archive.writestr(
        "train.txt",
        "\n".join(train_lines) + "\n"
    )

with OUTPUT_CSV.open(
    "w", newline="", encoding="utf-8"
) as file:

    writer = csv.DictWriter(
        file,
        fieldnames=[
            "filename",
            "predicted_boxes",
            "requires_manual_review",
        ]
    )

    writer.writeheader()
    writer.writerows(summary)

print("\n=== HASIL PRE-LABELING ===")
print("Total foto:", len(images))
print("Total bounding box awal:", total_boxes)
print("Foto tanpa prediksi:", empty_images)

for class_id, name in CLASSES.items():
    print(
        f"{name}: {class_counts[class_id]} prediksi"
    )

print("\nZIP CVAT:", OUTPUT_ZIP)
print("Ringkasan:", OUTPUT_CSV)

print(
    "\nSELESAI. Semua anotasi masih harus "
    "diperiksa dan diperbaiki di CVAT."
)
