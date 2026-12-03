
from pathlib import Path
import csv

ROOT = Path(__file__).resolve().parent.parent
METADATA = ROOT / "dataset/metadata.csv"
VIDEO = ROOT / "dataset/videos/demo/video_demo.mp4"

if not VIDEO.exists():
    raise FileNotFoundError(f"Video tidak ditemukan: {VIDEO}")

with METADATA.open("r", newline="", encoding="utf-8") as file:
    reader = csv.DictReader(file)
    fieldnames = reader.fieldnames
    rows = list(reader)

expected = [
    "image_path",
    "split",
    "session_id",
    "capture_date",
    "location_id",
    "source_id",
    "is_background",
]

if fieldnames != expected:
    raise ValueError("Format kolom metadata.csv tidak sesuai.")

video_path = "dataset/videos/demo/video_demo.mp4"

if any(row["image_path"] == video_path for row in rows):
    print("Metadata video sudah tersedia.")
else:
    print("Masukkan informasi pengambilan video:")
    session_id = input("Session ID: ").strip()
    capture_date = input("Tanggal (YYYY-MM-DD): ").strip()
    location_id = input("Location ID: ").strip()
    source_id = input("Source ID: ").strip()

    if not all([session_id, capture_date, location_id, source_id]):
        raise ValueError("Semua informasi wajib diisi.")

    from datetime import date
    date.fromisoformat(capture_date)

    with METADATA.open(
        "a", newline="", encoding="utf-8"
    ) as file:
        writer = csv.DictWriter(file, fieldnames=expected)

        writer.writerow({
            "image_path": video_path,
            "split": "demo",
            "session_id": session_id,
            "capture_date": capture_date,
            "location_id": location_id,
            "source_id": source_id,
            "is_background": "0",
        })

    print("Metadata video berhasil ditambahkan.")
