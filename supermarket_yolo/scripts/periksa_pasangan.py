
from pathlib import Path

# Lokasi folder utama proyek
ROOT = Path(__file__).resolve().parent.parent

# Lokasi gambar baru
IMAGE_DIR = ROOT / "dataset/raw/sesi_02"

# Lokasi hasil labeling CVAT
LABEL_DIR = (
    ROOT / "dataset/annotated_import/sesi_02/labels/train"
)

EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}

# Ambil semua gambar
images = {
    p.stem: p
    for p in IMAGE_DIR.rglob("*")
    if p.is_file() and p.suffix.lower() in EXTENSIONS
}

# Ambil semua file label
labels = {
    p.stem: p
    for p in LABEL_DIR.glob("*.txt")
}

# Bandingkan nama gambar dan label
matched = set(images) & set(labels)
without_labels = set(images) - set(labels)
without_images = set(labels) - set(images)

print("\n=== PEMERIKSAAN DATASET 02 ===")
print("Jumlah gambar:", len(images))
print("Jumlah label:", len(labels))
print("Pasangan cocok:", len(matched))

print("\nGambar tanpa label:")
if without_labels:
    for name in sorted(without_labels):
        print("-", name)
else:
    print("Tidak ada")

print("\nLabel tanpa gambar:")
if without_images:
    for name in sorted(without_images):
        print("-", name)
else:
    print("Tidak ada")

print("\nPemeriksaan selesai.")
