#!/usr/bin/env python3
"""Audit format, statistik, metadata sumber, dan indikasi data leakage.

Pemakaian dari root proyek:
    python scripts/periksa_dataset.py
    python scripts/periksa_dataset.py --require-metadata
    python scripts/periksa_dataset.py --near-threshold 4

Exit code: 0 = tidak ada ERROR; 2 = ada ERROR (WARN tetap ditampilkan).
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import sys
from collections import Counter, defaultdict
from datetime import date
from itertools import combinations
from pathlib import Path

import yaml
from PIL import Image, ImageStat, UnidentifiedImageError

SPLITS = ("train", "val", "test", "demo")
EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}
VIDEO_EXTENSIONS = {".mp4", ".mov", ".avi", ".mkv"}


def check_label(label_path: Path, class_names: list[str], add_issue) -> Counter:
    """Pastikan format: class_id x_center y_center width height (ternormalisasi)."""
    objects: Counter = Counter()
    if not label_path.exists():
        return objects  # Tidak ada label dapat bermakna background; periksa metadata.
    try:
        lines = label_path.read_text(encoding="utf-8-sig").splitlines()
    except (OSError, UnicodeError) as exc:
        add_issue("ERROR", "LABEL_UNREADABLE", label_path, str(exc))
        return objects

    seen_rows = set()
    for lineno, line in enumerate(lines, 1):
        row = line.strip()
        if not row:
            continue
        parts = row.split()
        if len(parts) != 5:
            add_issue("ERROR", "BAD_FORMAT", label_path, f"baris {lineno}: wajib 5 kolom, ada {len(parts)}")
            continue
        try:
            # Tolak class ID pecahan (seperti 1.5) dan nilai NaN/inf.
            class_id = int(parts[0])
            xywh = [float(v) for v in parts[1:]]
        except ValueError:
            add_issue("ERROR", "BAD_NUMBER", label_path, f"baris {lineno}: angka / class ID tidak valid")
            continue
        if not (0 <= class_id < len(class_names)):
            add_issue("ERROR", "BAD_CLASS", label_path, f"baris {lineno}: class_id={class_id} di luar 0..{len(class_names)-1}")
            continue
        x, y, w, h = xywh
        if not all(math.isfinite(v) for v in xywh):
            add_issue("ERROR", "NON_FINITE", label_path, f"baris {lineno}: NaN / Inf tidak diizinkan")
            continue
        if not (0 <= x <= 1 and 0 <= y <= 1 and 0 < w <= 1 and 0 < h <= 1):
            add_issue("ERROR", "BAD_XYWH", label_path, f"baris {lineno}: nilai x/y/w/h wajib pada rentang 0..1, w/h > 0")
            continue
        eps = 1e-6
        if x - w / 2 < -eps or x + w / 2 > 1 + eps or y - h / 2 < -eps or y + h / 2 > 1 + eps:
            add_issue("ERROR", "BOX_OUTSIDE_IMAGE", label_path, f"baris {lineno}: bbox keluar batas gambar")
            continue
        signature = (class_id, *[round(v, 6) for v in xywh])
        if signature in seen_rows:
            add_issue("WARN", "DUPLICATE_BOX", label_path, f"baris {lineno}: box sama/nyaris sama dalam gambar")
        seen_rows.add(signature)
        objects[class_id] += 1
    return objects


def dhash(image: Image.Image) -> int:
    """Hash visual 64-bit sederhana; hanya indikasi (dapat false positive/negative)."""
    im = image.convert("L").resize((9, 8), Image.Resampling.LANCZOS)
    px = im.tobytes()  # hindari getdata() yang deprecated di Pillow terbaru
    value = 0
    for y in range(8):
        for x in range(8):
            value = (value << 1) | int(px[y * 9 + x] > px[y * 9 + x + 1])
    return value


def load_metadata(path: Path, project_dir: Path, add_issue):
    """metadata.csv harus mengaitkan tiap gambar dengan sesi dan sumber asli."""
    rows = {}
    if not path.exists():
        add_issue("WARN", "NO_METADATA", path, "metadata.csv tidak ada; leakage antarsesi tidak dapat dipastikan")
        return rows
    required = {"image_path", "split", "session_id", "capture_date", "location_id", "source_id", "is_background"}
    with path.open(newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        missing = required - set(reader.fieldnames or [])
        if missing:
            add_issue("ERROR", "BAD_METADATA_HEADER", path, f"kolom hilang: {sorted(missing)}")
            return rows
        for row_num, row in enumerate(reader, start=2):
            raw = (row.get("image_path") or "").strip()
            if not raw:
                add_issue("ERROR", "EMPTY_METADATA_PATH", path, f"baris {row_num}")
                continue
            # Semua path di metadata relatif terhadap root proyek.
            p = (project_dir / raw).resolve()
            if not p.is_relative_to(project_dir.resolve()):
                add_issue("ERROR", "BAD_METADATA_PATH", path, f"baris {row_num}: di luar root proyek")
                continue
            if p in rows:
                add_issue("ERROR", "DUPLICATE_METADATA", path, f"baris {row_num}: {raw} muncul dua kali")
            rows[p] = {k: (v or "").strip() for k, v in row.items() if k is not None}
            r = rows[p]
            if r["split"] not in SPLITS:
                add_issue("ERROR", "BAD_METADATA_SPLIT", path, f"baris {row_num}: split {r['split']!r}")
            for key in ("session_id", "capture_date", "location_id", "source_id"):
                if not r[key]:
                    add_issue("WARN", "INCOMPLETE_METADATA", path, f"baris {row_num}: {key} kosong")
            if r["capture_date"]:
                try:
                    date.fromisoformat(r["capture_date"])
                except ValueError:
                    add_issue("ERROR", "BAD_DATE", path, f"baris {row_num}: tanggal harus YYYY-MM-DD")
            if r["is_background"] not in ("0", "1"):
                add_issue("ERROR", "BAD_BACKGROUND_FLAG", path, f"baris {row_num}: is_background wajib 0 atau 1")
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    root_default = Path(__file__).resolve().parent.parent
    parser.add_argument("--root", type=Path, default=root_default, help="root proyek (default: otomatis)")
    parser.add_argument("--require-metadata", action="store_true", help="setiap gambar wajib punya metadata lengkap")
    parser.add_argument("--near-threshold", type=int, default=4, help="jarak Hamming dHash maks. (default: 4)")
    parser.add_argument("--no-near-duplicates", action="store_true", help="lewati uji kesamaan visual")
    args = parser.parse_args()
    if not 0 <= args.near_threshold <= 64:
        parser.error("--near-threshold harus antara 0 dan 64")
    root = args.root.resolve()
    issues: list[dict] = []

    def issue(level, code, p, detail):
        issues.append({"level": level, "code": code, "path": str(p), "detail": detail})

    yaml_path = root / "data.yaml"
    if not yaml_path.is_file():
        print(f"ERROR: data.yaml tidak ditemukan: {yaml_path}", file=sys.stderr)
        return 2
    try:
        data = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
        names = data["names"]
        if isinstance(names, dict):
            keys = sorted(int(k) for k in names)
            if keys != list(range(len(keys))):
                raise ValueError("names wajib berindeks berurutan dari 0")
            names = [str(names[i] if i in names else names[str(i)]) for i in keys]
        elif isinstance(names, list):
            names = [str(x) for x in names]
        else:
            raise ValueError("names harus list atau dict")
        if not (3 <= len(names) <= 5):
            issue("WARN", "CLASS_COUNT", yaml_path, "proyek ini disarankan memiliki 3–5 kelas")
        # Tanpa path pada YAML, Ultralytics memakai root file YAML.
        base = Path(data.get("path") or root)
        if not base.is_absolute():
            base = (root / base).resolve()
        for split in ("train", "val", "test"):
            if not isinstance(data.get(split), str):
                raise ValueError(f"{split} wajib string path pada proyek ini")
    except (OSError, yaml.YAMLError, KeyError, ValueError, TypeError) as exc:
        print(f"ERROR: data.yaml invalid: {exc}", file=sys.stderr)
        return 2

    metadata = load_metadata(root / "dataset" / "metadata.csv", root, issue)
    image_rows = []
    image_paths = set()
    files_sha = defaultdict(list)
    visual_hashes = defaultdict(list)  # by split
    stats = {}

    for split in SPLITS:
        if split != "demo":
            image_dir = (base / data[split]).resolve()
            # Label dir diasumsikan sibling images/ dan labels/.
            # images/train/... -> labels/train/...
            if "images" not in image_dir.parts:
                issue("ERROR", "BAD_IMAGE_FOLDER", image_dir, "direktori split harus berada di bawah folder images")
                continue
            parts = list(image_dir.parts)
            idx = len(parts) - 1 - parts[::-1].index("images")
            parts[idx] = "labels"
            label_dir = Path(*parts)
        else:
            image_dir = root / "dataset" / "images" / "demo"
            label_dir = None

        if not image_dir.is_dir():
            issue("ERROR", "SPLIT_FOLDER_MISSING", image_dir, "folder tidak ditemukan")
            continue
        imgs = sorted(p for p in image_dir.rglob("*") if p.is_file() and p.suffix.lower() in EXTENSIONS)
        if not imgs and split != "demo":
            issue("WARN", "EMPTY_SPLIT", image_dir, "folder gambar kosong")
        observed_labels = set()
        total_obj = Counter()
        class_image_count = Counter()
        backgrounds = 0
        invalid_images = 0

        for p in imgs:
            rp = p.resolve()
            image_paths.add(rp)
            rel = p.relative_to(image_dir)
            label = (label_dir / rel).with_suffix(".txt") if label_dir is not None else None
            m = metadata.get(rp)
            issues_before = len(issues)
            obj = check_label(label, names, issue) if label else Counter()
            label_invalid = any(i["level"] == "ERROR" for i in issues[issues_before:])
            if label and label.exists():
                observed_labels.add(label.resolve())
            if label_dir is not None:
                total_obj.update(obj)
                class_image_count.update(obj.keys())
                if sum(obj.values()) == 0 and not label_invalid:
                    backgrounds += 1
                    if label and not label.exists() and (not m or m.get("is_background") != "1"):
                        issue("WARN", "MISSING_LABEL", p, "diasumsikan background; pastikan objek target memang tidak ada")
            try:
                with Image.open(p) as im:
                    im.load()  # Decode sungguhan, bukan sekadar membaca header
                    size = im.size
                    hsh = dhash(im) if not args.no_near_duplicates else None
                    mean_rgb = tuple(ImageStat.Stat(im.convert("RGB").resize((16, 16))).mean) if hsh is not None else None
                if size[0] <= 0 or size[1] <= 0:
                    raise ValueError("ukuran gambar tidak valid")
                digest = hashlib.sha256(p.read_bytes()).hexdigest()
                files_sha[digest].append((split, p))
                if hsh is not None:
                    visual_hashes[split].append((hsh, size, mean_rgb, p))
            except (OSError, ValueError, UnidentifiedImageError) as exc:
                invalid_images += 1
                issue("ERROR", "IMAGE_CORRUPT", p, str(exc))

            if m:
                if m["split"] != split:
                    issue("ERROR", "METADATA_SPLIT_MISMATCH", p, f"metadata={m['split']}, folder={split}")
                flag = m["is_background"]
                if flag == "1" and sum(obj.values()) > 0 and split != "demo":
                    issue("ERROR", "BACKGROUND_HAS_OBJECTS", p, "ditandai background tetapi label ada objek")
                if flag == "0" and sum(obj.values()) == 0 and split != "demo":
                    issue("ERROR", "FOREGROUND_NO_OBJECTS", p, "is_background=0 tetapi label tidak berisi bbox")
                if args.require_metadata and any(not m.get(k) for k in ("session_id", "capture_date", "location_id", "source_id")):
                    issue("ERROR", "METADATA_INCOMPLETE", p, "metadata sesi/tanggal/lokasi/sumber wajib lengkap")
            else:
                issue("ERROR" if args.require_metadata else "WARN", "IMAGE_NO_METADATA", p, "gambar belum tercatat di dataset/metadata.csv")
            image_rows.append((split, p, m))

        if label_dir is not None:
            if not label_dir.exists():
                issue("WARN", "LABEL_DIR_MISSING", label_dir, "folder label belum ada")
            else:
                for label in label_dir.rglob("*.txt"):
                    if label.resolve() not in observed_labels:
                        issue("ERROR", "ORPHAN_LABEL", label, "tidak memiliki pasangan gambar yang sesuai")

        stats[split] = {
            "images": len(imgs),
            "backgrounds": backgrounds if label_dir else None,
            "background_pct": round(backgrounds / len(imgs) * 100, 2) if imgs and label_dir else None,
            "corrupt_images": invalid_images,
            "objects_per_class": {name: total_obj[i] for i, name in enumerate(names)} if label_dir else {},
            "images_per_class": {name: class_image_count[i] for i, name in enumerate(names)} if label_dir else {},
        }
        if split == "train" and imgs and not 5 <= stats[split]["background_pct"] <= 10:
            issue("WARN", "BACKGROUND_RATIO", image_dir, "target background training 5–10% (bukan persyaratan YOLO)")

    # Alternatif set demo: video 1–2 menit dari sesi yang benar-benar baru.
    video_dir = root / "dataset" / "videos" / "demo"
    videos = sorted(p for p in video_dir.rglob("*") if p.is_file() and p.suffix.lower() in VIDEO_EXTENSIONS) if video_dir.exists() else []
    stats.setdefault("demo", {})["videos"] = len(videos)
    for video in videos:
        rp = video.resolve()
        image_paths.add(rp)  # Untuk cek baris metadata orphan.
        m = metadata.get(rp)
        if not m:
            issue("ERROR" if args.require_metadata else "WARN", "VIDEO_NO_METADATA", video,
                  "catat video demo dalam metadata.csv dengan split=demo")
        else:
            if m.get("split") != "demo":
                issue("ERROR", "VIDEO_BAD_SPLIT", video, "video demo hanya boleh di split=demo")
            if args.require_metadata and any(not m.get(k) for k in ("session_id", "capture_date", "location_id", "source_id")):
                issue("ERROR", "VIDEO_METADATA_INCOMPLETE", video, "metadata sumber video tidak lengkap")
        image_rows.append(("demo", video, m))
        try:
            import cv2  # Optional; hanya diimpor jika benar-benar ada video demo.
            cap = cv2.VideoCapture(str(video))
            fps = cap.get(cv2.CAP_PROP_FPS)
            frames = cap.get(cv2.CAP_PROP_FRAME_COUNT)
            cap.release()
            if fps <= 0 or frames <= 0:
                issue("WARN", "VIDEO_DURATION_UNKNOWN", video, "durasi tidak dapat dibaca")
            else:
                seconds = frames / fps
                if not 60 <= seconds <= 120:
                    issue("WARN", "VIDEO_DURATION", video, f"durasi {seconds:.1f} dtk; target 60–120 dtk")
        except ImportError:
            issue("WARN", "OPENCV_NOT_INSTALLED", video, "durasi video tidak dapat diperiksa tanpa opencv-python")

    if stats.get("test", {}).get("images", 0) != 150:
        issue("WARN", "TEST_SIZE", root / "dataset/images/test", "target 150 gambar test berlabel primer; audit kembali setelah terkumpul")
    if stats.get("demo", {}).get("images", 0) != 30 and not videos:
        issue("WARN", "DEMO_SIZE", root / "dataset/images/demo", "target 30 gambar demo atau video 1–2 menit")

    # Cegah label/file hash yang sama di split berbeda.
    for copies in files_sha.values():
        splits = {s for s, _ in copies}
        if len(splits) > 1:
            issue("ERROR", "EXACT_LEAK", copies[0][1], ", ".join(f"{s}:{p.name}" for s, p in copies))

    # Cegah kebocoran akibat gambar berasal dari sesi/video asli yang sama.
    for field in ("session_id", "source_id"):
        group = defaultdict(lambda: defaultdict(list))
        for split, p, m in image_rows:
            if m and m.get(field):
                group[m[field]][split].append(p)
        for value, bysplit in group.items():
            if len(bysplit) > 1:
                issue("ERROR", "SESSION_LEAK" if field == "session_id" else "SOURCE_LEAK",
                      next(iter(next(iter(bysplit.values())))),
                      f"{field}={value!r} digunakan pada split {sorted(bysplit)}")

    # Test idealnya sesi + hari/lokasi yang independen dari train/val.
    test_meta = [m for split, _, m in image_rows if split == "test" and m]
    training_meta = [m for split, _, m in image_rows if split in ("train", "val") and m]
    for field in ("capture_date", "location_id"):
        t = {m[field] for m in test_meta if m.get(field)}
        tr = {m[field] for m in training_meta if m.get(field)}
        common = t & tr
        if common:
            issue("WARN", "TEST_DOMAIN_OVERLAP", root / "dataset/metadata.csv",
                  f"test dan train/val berbagi {field}: {sorted(common)[:8]}. Pastikan independen antar sesi")

    if not args.no_near_duplicates:
        # Mencari near-duplicate LINTAS split saja; batasi laporan per pasangan split.
        for a, b in combinations(SPLITS, 2):
            found = 0
            for ha, sa, ca, pa in visual_hashes[a]:
                for hb, sb, cb, pb in visual_hashes[b]:
                    if abs(sa[0] / sa[1] - sb[0] / sb[1]) > 0.03:
                        continue
                    # Hindari false-positive dHash pada dua foto polos berbeda warna.
                    if sum(abs(x - y) for x, y in zip(ca, cb)) / 3 > 15:
                        continue
                    dist = (ha ^ hb).bit_count()
                    if dist <= args.near_threshold:
                        found += 1
                        if found <= 25:
                            issue("WARN", "VISUAL_NEAR_DUPLICATE", pa,
                                  f"{a} vs {b}, dHash distance={dist}; kandidat {pb} (periksa manual)")
            if found > 25:
                issue("WARN", "VISUAL_DUPLICATE_TRUNCATED", root,
                      f"{a} vs {b}: {found} kandidat; hanya 25 pertama ditampilkan")

    for p in metadata:
        if p not in image_paths:
            issue("WARN", "METADATA_ORPHAN", p, "metadata merujuk gambar yang tidak ada di split")

    output_dir = root / "outputs"
    output_dir.mkdir(parents=True, exist_ok=True)
    report = {
        "dataset_yaml": str(yaml_path),
        "classes": names,
        "stats": stats,
        "issue_counts": dict(Counter(i["level"] for i in issues)),
        "issues": issues,
    }
    (output_dir / "dataset_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    with (output_dir / "dataset_issues.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=("level", "code", "path", "detail"))
        writer.writeheader()
        writer.writerows(issues)

    print("\n=== AUDIT DATASET YOLO ===")
    print("Kelas:", ", ".join(names))
    for split in SPLITS:
        s = stats.get(split, {})
        print(f"\n[{split}] images={s.get('images', 0)} | videos={s.get('videos', 0)} | background={s.get('backgrounds', '-')} | corrupt={s.get('corrupt_images', 0)}")
        for cls, count in s.get("objects_per_class", {}).items():
            print(f"  {cls:22} objects={count:5}  images={s['images_per_class'][cls]:5}")
    print("\nMasalah:", dict(Counter(x["level"] for x in issues)))
    for i in issues[:30]:
        print(f"  [{i['level']}] {i['code']}: {i['path']} | {i['detail']}")
    if len(issues) > 30:
        print(f"  ... dan {len(issues) - 30} isu lain (lihat outputs/dataset_issues.csv)")
    print("\nLaporan: outputs/dataset_report.json dan outputs/dataset_issues.csv")
    return 2 if any(i["level"] == "ERROR" for i in issues) else 0


if __name__ == "__main__":
    raise SystemExit(main())
