
from pathlib import Path
from datetime import datetime
import csv
import shutil

ROOT = Path(__file__).resolve().parent.parent
METADATA = ROOT / "dataset/metadata.csv"

# Baca metadata lama
with METADATA.open(
    "r", newline="", encoding="utf-8"
) as file:
    reader = csv.DictReader(file)
    columns = reader.fieldnames
    rows = list(reader)

if not columns or not {
    "image_path", "split", "source_id"
}.issubset(columns):
    raise ValueError("Kolom metadata tidak lengkap.")

updated_test = 0
updated_demo = 0

for row in rows:
    path = row["image_path"]

    # Video demo
    if path == "dataset/videos/demo/video_demo.mp4":
        if row["source_id"].strip() == "phone":
            row["source_id"] = "demo_video_20261202"
            updated_demo += 1

    # Foto test Dataset 01
    elif (
        row["split"] == "test"
        and path.startswith("dataset/images/test/test01_")
    ):
        if row["source_id"].strip() == "phone":
            row["source_id"] = "test_foto_20261125"
            updated_test += 1

if updated_test == 0 and updated_demo == 0:
    print("Tidak ada source_id 'phone' yang perlu diperbaiki.")
else:
    # Backup file sebelum perubahan
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    backup = METADATA.with_name(
        f"metadata_backup_{timestamp}.csv"
    )

    shutil.copy2(METADATA, backup)

    # Simpan metadata baru
    with METADATA.open(
        "w", newline="", encoding="utf-8"
    ) as file:
        writer = csv.DictWriter(
            file, fieldnames=columns
        )
        writer.writeheader()
        writer.writerows(rows)

    print("Metadata berhasil diperbarui.")
    print("Foto test diperbarui:", updated_test)
    print("Video demo diperbarui:", updated_demo)
    print("Backup:", backup)

print("\nSelesai.")
