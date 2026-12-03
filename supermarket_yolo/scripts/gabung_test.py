
from pathlib import Path
from collections import Counter
from datetime import date
import argparse
import csv
import hashlib
import math
import shutil
import yaml

# ==========================================
# 1. LOKASI PROJECT
# ==========================================

ROOT = Path(__file__).resolve().parent.parent
DATASET = ROOT / "dataset"

IMAGE_SOURCE = DATASET / "raw/test_01"
ANNOTATION_DIR = DATASET / "annotated_import/test_01"

IMAGE_TARGET = DATASET / "images/test"
LABEL_TARGET = DATASET / "labels/test"

METADATA = DATASET / "metadata.csv"

EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}

FIELDS = [
    "image_path",
    "split",
    "session_id",
    "capture_date",
    "location_id",
    "source_id",
    "is_background",
]


# ==========================================
# 2. FUNGSI BANTUAN
# ==========================================

def get_names(path):
    with path.open(encoding="utf-8") as file:
        config = yaml.safe_load(file)

    names = config["names"]

    if isinstance(names, list):
        return dict(enumerate(names))

    return {int(k): v for k, v in names.items()}


def file_hash(path):
    digest = hashlib.sha256()

    with path.open("rb") as file:
        for chunk in iter(
            lambda: file.read(1024 * 1024), b""
        ):
            digest.update(chunk)

    return digest.hexdigest()


def validate_label(path, names):
    count = Counter()

    for line_number, line in enumerate(
        path.read_text(encoding="utf-8").splitlines(), 1
    ):
        if not line.strip():
            continue

        parts = line.split()

        if len(parts) != 5:
            raise ValueError(
                f"Format label salah: {path}:{line_number}"
            )

        class_id = int(parts[0])
        x, y, w, h = map(float, parts[1:])

        if class_id not in names:
            raise ValueError(
                f"ID kelas tidak valid: {path}"
            )

        if not all(
            math.isfinite(v) for v in (x, y, w, h)
        ):
            raise ValueError(f"Koordinat invalid: {path}")

        if not (
            0 <= x <= 1 and 0 <= y <= 1
            and 0 < w <= 1 and 0 < h <= 1
            and x - w / 2 >= -1e-6
            and y - h / 2 >= -1e-6
            and x + w / 2 <= 1 + 1e-6
            and y + h / 2 <= 1 + 1e-6
        ):
            raise ValueError(
                f"Bounding box di luar gambar: {path}"
            )

        count[class_id] += 1

    return count


# ==========================================
# 3. PENGGABUNGAN
# ==========================================

def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--apply", action="store_true")
    parser.add_argument("--session", default="")
    parser.add_argument("--date", default="")
    parser.add_argument("--location", default="")
    parser.add_argument("--source", default="")

    args = parser.parse_args()

    if not IMAGE_SOURCE.exists():
        raise FileNotFoundError(IMAGE_SOURCE)

    if not ANNOTATION_DIR.exists():
        raise FileNotFoundError(ANNOTATION_DIR)

    names = get_names(ROOT / "data.yaml")

    yaml_files = list(
        ANNOTATION_DIR.rglob("data.yaml")
    )

    if len(yaml_files) != 1:
        raise ValueError(
            "Harus ditemukan tepat satu data.yaml "
            "hasil ekspor CVAT."
        )

    export_names = get_names(yaml_files[0])

    if names != export_names:
        raise ValueError(
            "Urutan kelas CVAT berbeda dari "
            "data.yaml proyek."
        )

    # Ambil gambar test asli
    images = sorted(
        p for p in IMAGE_SOURCE.rglob("*")
        if p.is_file()
        and p.suffix.lower() in EXTENSIONS
    )

    if not images:
        raise ValueError("Foto test tidak ditemukan.")

    image_names = [p.stem for p in images]

    if len(image_names) != len(set(image_names)):
        raise ValueError(
            "Ada foto dengan nama dasar duplikat."
        )

    # Temukan anotasi di folder labels hasil CVAT
    label_paths = [
        p for p in ANNOTATION_DIR.rglob("*.txt")
        if "labels" in p.relative_to(
            ANNOTATION_DIR
        ).parts
    ]

    labels = {}

    for label in label_paths:
        if label.stem in labels:
            raise ValueError(
                f"Label duplikat: {label.stem}"
            )

        labels[label.stem] = label

    missing_labels = [
        image for image in images
        if image.stem not in labels
    ]

    extra_labels = set(labels) - set(image_names)

    if extra_labels:
        raise ValueError(
            "Label tanpa gambar: "
            + ", ".join(sorted(extra_labels))
        )

    if missing_labels:
        print("\nFOTO TANPA LABEL:")
        for image in missing_labels:
            print("-", image.name)

        raise ValueError(
            "Periksa foto di atas. Jika benar-benar "
            "background, buat file TXT kosong "
            "dengan nama yang sama sebelum lanjut."
        )

    # Baca metadata lama
    with METADATA.open(
        newline="", encoding="utf-8"
    ) as file:
        reader = csv.DictReader(file)

        if reader.fieldnames != FIELDS:
            raise ValueError(
                "Header metadata.csv tidak sesuai."
            )

        existing_rows = list(reader)

    known_paths = {
        row["image_path"]
        for row in existing_rows
    }

    if args.apply:
        if not all([
            args.session,
            args.date,
            args.location,
            args.source,
        ]):
            raise ValueError(
                "Semua metadata wajib diisi."
            )

        date.fromisoformat(args.date)

        # Pastikan test tidak memakai sesi/sumber train-val
        for row in existing_rows:
            if row["split"] in ("train", "val"):
                if (
                    row["session_id"] == args.session
                    or row["source_id"] == args.source
                ):
                    raise ValueError(
                        "Session/source sudah ada "
                        "di train atau validation."
                    )

    # Periksa duplikasi gambar lintas split
    existing_hashes = set()

    for split in ("train", "val", "test"):
        folder = DATASET / "images" / split

        if not folder.exists():
            continue

        for image in folder.rglob("*"):
            if (
                image.is_file()
                and image.suffix.lower() in EXTENSIONS
            ):
                existing_hashes.add(file_hash(image))

    seen_hashes = set()
    records = []
    totals = Counter()
    backgrounds = 0

    for image in images:
        label = labels[image.stem]
        objects = validate_label(label, names)

        totals.update(objects)

        if sum(objects.values()) == 0:
            backgrounds += 1

        image_hash = file_hash(image)

        if image_hash in existing_hashes:
            raise ValueError(
                f"Foto sudah ada di dataset: {image.name}"
            )

        if image_hash in seen_hashes:
            raise ValueError(
                f"Foto duplikat di test_01: {image.name}"
            )

        seen_hashes.add(image_hash)

        new_stem = f"test01_{image.stem}"

        dest_image = (
            IMAGE_TARGET
            / f"{new_stem}{image.suffix.lower()}"
        )

        dest_label = LABEL_TARGET / f"{new_stem}.txt"

        if dest_image.exists() or dest_label.exists():
            raise FileExistsError(
                f"File sudah ada: {new_stem}"
            )

        relative_path = dest_image.relative_to(
            ROOT
        ).as_posix()

        if relative_path in known_paths:
            raise ValueError(
                f"Metadata sudah ada: {relative_path}"
            )

        records.append((
            image,
            label,
            dest_image,
            dest_label,
            relative_path,
            objects,
        ))

    print("\n=== PEMERIKSAAN TEST DATASET ===")
    print("Jumlah gambar:", len(records))
    print("Jumlah label:", len(labels))
    print("Background:", backgrounds)

    print("\nJumlah objek per kelas:")
    for class_id, name in names.items():
        print(f"{name}: {totals[class_id]}")

    if not args.apply:
        print("\nPEMERIKSAAN BERHASIL.")
        print("Belum ada file yang disalin.")
        print("Gunakan --apply untuk menggabungkan.")
        return

    # ======================================
    # 4. SALIN FILE DAN UPDATE METADATA
    # ======================================

    IMAGE_TARGET.mkdir(parents=True, exist_ok=True)
    LABEL_TARGET.mkdir(parents=True, exist_ok=True)

    new_rows = []

    for (
        image, label, dest_image,
        dest_label, relative_path, objects
    ) in records:

        shutil.copy2(image, dest_image)
        shutil.copy2(label, dest_label)

        new_rows.append({
            "image_path": relative_path,
            "split": "test",
            "session_id": args.session,
            "capture_date": args.date,
            "location_id": args.location,
            "source_id": args.source,
            "is_background": (
                "1" if sum(objects.values()) == 0
                else "0"
            ),
        })

    with METADATA.open(
        "a", newline="", encoding="utf-8"
    ) as file:
        writer = csv.DictWriter(
            file, fieldnames=FIELDS
        )
        writer.writerows(new_rows)

    print("\nPENGGABUNGAN BERHASIL!")
    print("Gambar test:", len(records))
    print("Metadata ditambahkan:", len(new_rows))


if __name__ == "__main__":
    main()
