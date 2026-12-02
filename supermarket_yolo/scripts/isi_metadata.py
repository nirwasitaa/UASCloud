
import csv
from pathlib import Path
from datetime import date

# Lokasi proyek
ROOT = Path(__file__).resolve().parent.parent

CSV_PATH = ROOT / "dataset" / "metadata.csv"
IMAGE_DIR = ROOT / "dataset" / "images" / "train"
LABEL_DIR = ROOT / "dataset" / "labels" / "train"

FIELDS = [
    "image_path",
    "split",
    "session_id",
    "capture_date",
    "location_id",
    "source_id",
    "is_background",
]

# Baca metadata yang sudah tersedia
with CSV_PATH.open("r", newline="", encoding="utf-8") as f:
    reader = csv.DictReader(f)

    if reader.fieldnames != FIELDS:
        raise ValueError("Header metadata.csv tidak sesuai")

    existing = {
        row["image_path"] for row in reader
    }

images = sorted(IMAGE_DIR.glob("*.jpeg"))
previous = {}

def ask(field, label):
    while True:
        default = previous.get(field, "")
        value = input(
            f"{label} [{default}]: "
        ).strip() or default

        if not value:
            print("Kolom ini wajib diisi.")
            continue

        if field == "capture_date":
            try:
                date.fromisoformat(value)
            except ValueError:
                print("Gunakan tanggal YYYY-MM-DD.")
                continue

        previous[field] = value
        return value

total = 0

for img in images:
    relative_path = img.relative_to(ROOT).as_posix()

    if relative_path in existing:
        continue

    print(f"\nFoto: {img.name}")

    session = ask("session_id", "ID sesi")
    capture = ask("capture_date", "Tanggal YYYY-MM-DD")
    location = ask("location_id", "ID lokasi")
    source = ask("source_id", "ID sumber")

    label_path = LABEL_DIR / f"{img.stem}.txt"

    if not label_path.exists():
        print(f"Label tidak ditemukan: {label_path}")
        continue

    is_background = (
        "1" if not label_path.read_text().strip()
        else "0"
    )

    row = {
        "image_path": relative_path,
        "split": "train",
        "session_id": session,
        "capture_date": capture,
        "location_id": location,
        "source_id": source,
        "is_background": is_background,
    }

    with CSV_PATH.open(
        "a", newline="", encoding="utf-8"
    ) as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writerow(row)

    existing.add(relative_path)
    total += 1

print(f"\nSelesai! {total} metadata ditambahkan.")
