
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# Foto dari Dataset 02
IMAGE_DIR = ROOT / "dataset/raw/sesi_02"

# Folder hasil labeling CVAT
LABEL_DIR = (
    ROOT / "dataset/annotated_import/sesi_02/labels/train"
)

# Hanya 14 foto yang sudah dipastikan background
BACKGROUND_NAMES = [
    "market1",
    "market11",
    "market13",
    "market14",
    "market16",
    "market17",
    "market18",
    "market19",
    "market2",
    "market23",
    "market3",
    "market4",
    "market5",
    "market6",
]

LABEL_DIR.mkdir(parents=True, exist_ok=True)

created = 0

for name in BACKGROUND_NAMES:
    images = [
        p for p in IMAGE_DIR.rglob("*")
        if p.is_file()
        and p.stem == name
        and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}
    ]

    if not images:
        print(f"Gambar tidak ditemukan: {name}")
        continue

    label_path = LABEL_DIR / f"{name}.txt"

    if label_path.exists():
        print(f"Label sudah ada, dilewati: {name}")
        continue

    # Membuat file kosong tanpa menghapus label lama
    label_path.touch(exist_ok=False)

    print(f"Background dibuat: {name}.txt")
    created += 1

print(f"\nSelesai! {created} label background dibuat.")
