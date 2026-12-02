
from pathlib import Path
from collections import Counter
from datetime import date
import argparse
import csv
import hashlib
import math
import shutil
import yaml

ROOT = Path(__file__).resolve().parent.parent
DATASET = ROOT / "dataset"

IMAGE_SOURCE = DATASET / "raw/sesi_02"
LABEL_SOURCE = (
    DATASET / "annotated_import/sesi_02/labels/train"
)
EXPORT_YAML = DATASET / "annotated_import/sesi_02/data.yaml"
MAIN_YAML = ROOT / "data.yaml"
METADATA = DATASET / "metadata.csv"

EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}
FIELDS = [
    "image_path", "split", "session_id",
    "capture_date", "location_id",
    "source_id", "is_background"
]


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def get_names(path):
    with path.open(encoding="utf-8") as file:
        cfg = yaml.safe_load(file)
    return {
        int(k): v for k, v in cfg["names"].items()
    }


def verify_label(path, total_classes):
    objects = Counter()

    for number, line in enumerate(
        path.read_text(encoding="utf-8").splitlines(), 1
    ):
        if not line.strip():
            continue

        parts = line.split()
        if len(parts) != 5:
            raise ValueError(f"Format salah: {path}:{number}")

        cls = int(parts[0])
        box = list(map(float, parts[1:]))

        if cls not in range(total_classes):
            raise ValueError(f"ID kelas salah: {path}:{number}")

        x, y, w, h = box

        if not all(math.isfinite(v) for v in box):
            raise ValueError(f"Nilai tidak valid: {path}")

        if not (
            0 <= x <= 1 and 0 <= y <= 1
            and 0 < w <= 1 and 0 < h <= 1
            and x - w / 2 >= -1e-6
            and y - h / 2 >= -1e-6
            and x + w / 2 <= 1 + 1e-6
            and y - h / 2 >= -1e-6
            and y + h / 2 <= 1 + 1e-6
        ):
            raise ValueError(f"Bounding box invalid: {path}")

        objects[cls] += 1

    return objects


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--split",
        choices=["train", "val", "test"],
        required=True,
    )
    parser.add_argument("--session", default="")
    parser.add_argument("--date", default="")
    parser.add_argument("--location", default="")
    parser.add_argument("--source", default="")
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args()

    main_names = get_names(MAIN_YAML)
    export_names = get_names(EXPORT_YAML)

    if main_names != export_names:
        raise ValueError(
            "Urutan kelas CVAT berbeda dengan data.yaml utama."
        )

    images = sorted(
        p for p in IMAGE_SOURCE.rglob("*")
        if p.is_file() and p.suffix.lower() in EXTENSIONS
    )

    if not images:
        raise ValueError("Tidak ada foto Dataset 02.")

    stems = [p.stem for p in images]
    if len(stems) != len(set(stems)):
        raise ValueError("Ada nama dasar gambar yang duplikat.")

    target_images = DATASET / "images" / args.split
    target_labels = DATASET / "labels" / args.split

    with METADATA.open(newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        if reader.fieldnames != FIELDS:
            raise ValueError("Header metadata.csv tidak sesuai.")
        existing_rows = list(reader)

    existing_paths = {
        row["image_path"] for row in existing_rows
    }

    if args.apply:
        if not all([
            args.session, args.date,
            args.location, args.source
        ]):
            raise ValueError(
                "Isi --session, --date, --location, "
                "dan --source dengan informasi asli."
            )

        date.fromisoformat(args.date)

        for row in existing_rows:
            if row["split"] != args.split:
                if (
                    row["session_id"] == args.session
                    or row["source_id"] == args.source
                ):
                    raise ValueError(
                        "Sesi atau sumber sudah digunakan "
                        "pada split lain. Risiko data leakage."
                    )

    existing_hashes = set()

    for split in ("train", "val", "test"):
        folder = DATASET / "images" / split
        for image in folder.rglob("*"):
            if image.is_file() and image.suffix.lower() in EXTENSIONS:
                existing_hashes.add(sha256(image))

    prepared = []
    counts = Counter()
    backgrounds = 0

    for image in images:
        label = LABEL_SOURCE / f"{image.stem}.txt"

        if not label.exists():
            raise FileNotFoundError(
                f"Belum ada label: {label.name}. "
                "Pastikan foto ini background atau "
                "lengkapi anotasi di CVAT."
            )

        objects = verify_label(label, len(main_names))
        counts.update(objects)

        if sum(objects.values()) == 0:
            backgrounds += 1

        new_stem = f"s02_{image.stem}"
        destination_image = (
            target_images / f"{new_stem}{image.suffix.lower()}"
        )
        destination_label = target_labels / f"{new_stem}.txt"

        rel = destination_image.relative_to(ROOT).as_posix()

        if destination_image.exists() or destination_label.exists():
            raise FileExistsError(
                f"File tujuan sudah ada: {new_stem}"
            )

        if rel in existing_paths:
            raise ValueError(f"Metadata sudah ada: {rel}")

        if sha256(image) in existing_hashes:
            raise ValueError(
                f"Gambar terduplikasi dengan dataset utama: {image}"
            )

        prepared.append(
            (image, label, destination_image,
             destination_label, rel, objects)
        )

    print("\n=== RENCANA PENGGABUNGAN DATASET ===")
    print("Split tujuan:", args.split)
    print("Jumlah gambar:", len(prepared))
    print("Gambar background:", backgrounds)

    for class_id, name in main_names.items():
        print(f"{name}: {counts[class_id]} objek")

    print("\nFoto lama tidak akan dihapus.")

    if not args.apply:
        print(
            "\nMODE PEMERIKSAAN SAJA. "
            "Tambahkan --apply untuk menyalin."
        )
        return

    target_images.mkdir(parents=True, exist_ok=True)
    target_labels.mkdir(parents=True, exist_ok=True)

    rows = []

    for image, label, dest_img, dest_lbl, rel, objects in prepared:
        shutil.copy2(image, dest_img)
        shutil.copy2(label, dest_lbl)

        rows.append({
            "image_path": rel,
            "split": args.split,
            "session_id": args.session,
            "capture_date": args.date,
            "location_id": args.location,
            "source_id": args.source,
            "is_background": (
                "1" if sum(objects.values()) == 0 else "0"
            ),
        })

    with METADATA.open("a", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=FIELDS)
        writer.writerows(rows)

    print(f"\nBerhasil menggabungkan {len(rows)} gambar.")


if __name__ == "__main__":
    main()
