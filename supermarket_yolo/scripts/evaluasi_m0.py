
"""
Evaluasi M0 - YOLO COCO pretrained tanpa fine-tuning.

Mode:
    preview  : Prediksi visual pada train, tanpa metrik UAS.
    evaluate : Metrik pada test final berlabel (>=150 gambar).

Output:
    outputs/m0_preview/
    outputs/m0_test/

Jalankan dari folder supermarket_yolo.
"""

import argparse
import csv
import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import yaml
import ultralytics
from PIL import Image, ImageDraw
from ultralytics import YOLO


ROOT = Path(__file__).resolve().parent.parent
IMAGE_EXT = {".jpg", ".jpeg", ".png", ".webp"}
IOU_THRESHOLDS = np.arange(0.50, 0.96, 0.05)


def read_yaml(path):
    with path.open(encoding="utf-8") as file:
        return yaml.safe_load(file) or {}


def get_classes():
    cfg = read_yaml(ROOT / "data.yaml")
    names = {int(k): v for k, v in cfg["names"].items()}

    if len(names) != 5 or sorted(names) != list(range(5)):
        raise ValueError("data.yaml harus memiliki ID kelas 0-4.")

    if cfg.get("nc", 5) != 5:
        raise ValueError("nc harus bernilai 5.")

    return names


def get_images(folder):
    if not folder.is_dir():
        raise FileNotFoundError(f"Folder tidak ada: {folder}")

    images = sorted(
        p for p in folder.iterdir()
        if p.is_file() and p.suffix.lower() in IMAGE_EXT
    )

    if not images:
        raise ValueError(f"Tidak ada gambar di {folder}")

    return images


def box_iou(a, b):
    x1 = max(a[0], b[0])
    y1 = max(a[1], b[1])
    x2 = min(a[2], b[2])
    y2 = min(a[3], b[3])

    intersection = max(0, x2 - x1) * max(0, y2 - y1)

    area_a = max(0, a[2] - a[0]) * max(0, a[3] - a[1])
    area_b = max(0, b[2] - b[0]) * max(0, b[3] - b[1])

    union = area_a + area_b - intersection
    return intersection / union if union > 0 else 0.0


def load_ground_truth(image, split, names):
    label_file = (
        ROOT / "dataset" / "labels" / split
        / f"{image.stem}.txt"
    )

    if not label_file.exists():
        raise FileNotFoundError(
            f"Label test tidak ditemukan: {label_file}"
        )

    with Image.open(image) as im:
        img_width, img_height = im.size

    objects = []

    for line_no, line in enumerate(
        label_file.read_text(encoding="utf-8").splitlines(), 1
    ):
        if not line.strip():
            continue

        values = line.split()

        if len(values) != 5:
            raise ValueError(
                f"Format label salah: {label_file}:{line_no}"
            )

        class_id = int(values[0])
        xc, yc, w, h = map(float, values[1:])

        if class_id not in names:
            raise ValueError(f"ID kelas tidak valid: {class_id}")

        if not (
            0 <= xc <= 1 and 0 <= yc <= 1
            and 0 < w <= 1 and 0 < h <= 1
            and xc - w / 2 >= -1e-6
            and yc - h / 2 >= -1e-6
            and xc + w / 2 <= 1 + 1e-6
            and yc + h / 2 <= 1 + 1e-6
        ):
            raise ValueError(
                f"Bounding box tidak valid: {label_file}:{line_no}"
            )

        box = [
            (xc - w / 2) * img_width,
            (yc - h / 2) * img_height,
            (xc + w / 2) * img_width,
            (yc + h / 2) * img_height,
        ]

        objects.append({"class_id": class_id, "box": box})

    return objects


def match_predictions(class_id, threshold, gts, predictions):
    """Greedy matching satu-ke-satu berdasarkan confidence."""
    n_gt = sum(
        sum(g["class_id"] == class_id for g in items)
        for items in gts.values()
    )

    candidates = sorted(
        (p for p in predictions if p["target_id"] == class_id),
        key=lambda p: p["confidence"],
        reverse=True,
    )

    used = defaultdict(set)
    tp_flags = []

    for pred in candidates:
        gt_items = gts[pred["image"]]
        best_iou = 0.0
        best_idx = None

        for idx, gt in enumerate(gt_items):
            if gt["class_id"] != class_id:
                continue

            if idx in used[pred["image"]]:
                continue

            score = box_iou(pred["box"], gt["box"])

            if score > best_iou:
                best_iou = score
                best_idx = idx

        matched = best_idx is not None and best_iou >= threshold

        if matched:
            used[pred["image"]].add(best_idx)

        tp_flags.append(int(matched))

    return candidates, tp_flags, n_gt


def calculate_ap(tp_flags, n_gt):
    """AP 101 titik interpolasi recall, pada satu ambang IoU."""
    if n_gt == 0:
        return None

    if not tp_flags:
        return 0.0

    tp = np.cumsum(tp_flags)
    fp = np.cumsum([1 - x for x in tp_flags])

    recall = tp / n_gt
    precision = tp / np.maximum(tp + fp, 1)

    points = np.linspace(0, 1, 101)

    ap = np.mean([
        np.max(precision[recall >= r])
        if np.any(recall >= r) else 0.0
        for r in points
    ])

    return float(ap)


def evaluate(gts, predictions, names, conf_threshold):
    per_class = []
    total_tp = 0
    total_fp = 0
    total_gt = 0

    for class_id, class_name in names.items():
        all_predictions, flags, n_gt = match_predictions(
            class_id, 0.50, gts, predictions
        )

        selected_flags = [
            flag for pred, flag in zip(all_predictions, flags)
            if pred["confidence"] >= conf_threshold
        ]

        # Matching harus dihitung ulang pada subset confidence.
        # Urutan prediksi tetap menurun, sehingga untuk filter
        # threshold bawah ini hasil matching tetap konsisten.
        tp = sum(selected_flags)
        fp = len(selected_flags) - tp

        ap_values = []

        for threshold in IOU_THRESHOLDS:
            _, matched_flags, _ = match_predictions(
                class_id, float(threshold), gts, predictions
            )
            ap_values.append(calculate_ap(matched_flags, n_gt))

        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / n_gt if n_gt else 0.0

        row = {
            "id": class_id,
            "class_name": class_name,
            "gt_objects": n_gt,
            "tp": tp,
            "fp": fp,
            "fn": n_gt - tp,
            "precision": precision,
            "recall": recall,
            "mAP50": ap_values[0],
            "mAP50_95": (
                float(np.mean(ap_values)) if n_gt else None
            ),
        }

        per_class.append(row)
        total_tp += tp
        total_fp += fp
        total_gt += n_gt

    valid = [r for r in per_class if r["gt_objects"] > 0]

    overall = {
        "precision": (
            total_tp / (total_tp + total_fp)
            if total_tp + total_fp else 0.0
        ),
        "recall": total_tp / total_gt if total_gt else 0.0,
        "mAP50": (
            float(np.mean([r["mAP50"] for r in valid]))
            if valid else None
        ),
        "mAP50_95": (
            float(np.mean([r["mAP50_95"] for r in valid]))
            if valid else None
        ),
        "gt_objects": total_gt,
        "evaluated_classes": len(valid),
    }

    return overall, per_class


def collect_errors(gts, predictions, conf_threshold):
    """Kelompokkan indikasi kesalahan M0 pada IoU 0.50."""
    errors = []
    by_image = defaultdict(list)

    for pred in predictions:
        by_image[pred["image"]].append(pred)

    for image_name, ground_truth in gts.items():
        raw_preds = by_image[image_name]

        mapped_preds = [
            p for p in raw_preds
            if p["target_id"] is not None
            and p["confidence"] >= conf_threshold
        ]

        used_predictions = set()

        for gt in ground_truth:
            options = [
                (idx, box_iou(pred["box"], gt["box"]))
                for idx, pred in enumerate(mapped_preds)
                if pred["target_id"] == gt["class_id"]
                and idx not in used_predictions
            ]

            if options:
                best_idx, best_iou = max(
                    options, key=lambda item: item[1]
                )

                if best_iou >= 0.50:
                    used_predictions.add(best_idx)
                    continue

            raw_overlap = sorted(
                [
                    (box_iou(p["box"], gt["box"]), p)
                    for p in raw_preds
                    if p["confidence"] >= conf_threshold
                ],
                key=lambda item: item[0],
                reverse=True,
            )

            if not raw_overlap or raw_overlap[0][0] < 0.10:
                error_type = "objek_terlewat"
            elif raw_overlap[0][0] < 0.50:
                error_type = "kotak_tidak_pas"
            elif raw_overlap[0][1]["target_id"] != gt["class_id"]:
                error_type = "salah_kelas"
            else:
                error_type = "objek_terlewat_atau_duplikasi"

            errors.append({
                "image": image_name,
                "type": error_type,
                "class_id": gt["class_id"],
                "details": "GT tidak memiliki pasangan benar",
            })

        for idx, pred in enumerate(mapped_preds):
            if idx not in used_predictions:
                errors.append({
                    "image": image_name,
                    "type": "deteksi_palsu_atau_duplikasi",
                    "class_id": pred["target_id"],
                    "details": pred["coco_label"],
                })

    return errors


def write_csv(path, rows, columns):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def save_failure_examples(
    images, gts, predictions, errors, names, output_dir
):
    """Hijau = ground truth; merah = prediksi COCO."""
    failed_images = set(e["image"] for e in errors)
    example_dir = output_dir / "contoh_kegagalan"
    example_dir.mkdir(parents=True, exist_ok=True)

    count = 0

    for image_path in images:
        if image_path.name not in failed_images:
            continue

        with Image.open(image_path) as source:
            canvas = source.convert("RGB")

        draw = ImageDraw.Draw(canvas)

        for gt in gts[image_path.name]:
            draw.rectangle(gt["box"], outline="lime", width=3)
            draw.text(
                (gt["box"][0], gt["box"][1]),
                "GT: " + names[gt["class_id"]],
                fill="lime",
            )

        for pred in predictions:
            if pred["image"] != image_path.name:
                continue
            if pred["confidence"] < 0.25:
                continue

            draw.rectangle(pred["box"], outline="red", width=2)
            draw.text(
                (pred["box"][0], pred["box"][1]),
                f"{pred['coco_label']} {pred['confidence']:.2f}",
                fill="red",
            )

        canvas.save(example_dir / f"{image_path.stem}_gagal.jpg")
        count += 1

        if count >= 10:
            break


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--mode",
        choices=["preview", "evaluate"],
        default="preview",
    )
    parser.add_argument(
        "--weights", default="models/legacy/yolo26n.pt"
    )
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    names = get_classes()

    weights = Path(args.weights)
    if not weights.is_absolute():
        weights = ROOT / weights

    if not weights.exists():
        raise FileNotFoundError(f"Model tidak ditemukan: {weights}")

    mapping_file = ROOT / "config/m0_coco_mapping.yaml"
    mapping_cfg = read_yaml(mapping_file)
    mapping = mapping_cfg.get("coco_to_target", {})

    if not isinstance(mapping, dict):
        raise ValueError("coco_to_target harus berupa dictionary.")

    target_to_id = {name: idx for idx, name in names.items()}

    for coco_name, target_name in mapping.items():
        if target_name not in target_to_id:
            raise ValueError(
                f"Target mapping tidak dikenal: {target_name}"
            )

    model = YOLO(str(weights))

    model_names = {
        int(k): v for k, v in model.names.items()
    }

    if (
        len(model_names) != 80
        or model_names.get(0) != "person"
    ):
        raise ValueError(
            "M0 harus memakai model deteksi COCO 80 kelas."
        )

    for coco_name in mapping:
        if coco_name not in model_names.values():
            raise ValueError(
                f"Kelas COCO tidak dikenal: {coco_name}"
            )

    split = "train" if args.mode == "preview" else "test"
    image_dir = ROOT / "dataset" / "images" / split
    images = get_images(image_dir)

    if args.mode == "evaluate" and len(images) < 150:
        raise ValueError(
            "Evaluasi final memerlukan minimal 150 gambar test "
            "berlabel dari sesi terpisah."
        )

    output_dir = ROOT / "outputs" / (
        "m0_preview" if args.mode == "preview" else "m0_test"
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    predictions = []
    gts = {}
    speeds = []

    print(f"Model: {weights.name}")
    print(f"Ultralytics: {ultralytics.__version__}")
    print(f"Mode: {args.mode}")
    print(f"Jumlah gambar: {len(images)}")

    for index, image_path in enumerate(images, 1):
        start = time.perf_counter()

        result = model.predict(
            source=str(image_path),
            conf=0.001 if args.mode == "evaluate" else args.conf,
            imgsz=args.imgsz,
            device=args.device,
            verbose=False,
        )[0]

        elapsed_ms = (time.perf_counter() - start) * 1000
        speeds.append(elapsed_ms)

        for box in result.boxes:
            coco_id = int(box.cls[0].item())
            coco_name = model_names[coco_id]
            target_name = mapping.get(coco_name)

            predictions.append({
                "image": image_path.name,
                "coco_id": coco_id,
                "coco_label": coco_name,
                "target_id": (
                    target_to_id[target_name]
                    if target_name is not None else None
                ),
                "confidence": float(box.conf[0].item()),
                "box": [
                    float(v) for v in box.xyxy[0].tolist()
                ],
            })

        if args.mode == "preview":
            result.save(
                filename=str(output_dir / f"{image_path.stem}_m0.jpg")
            )
        else:
            gts[image_path.name] = load_ground_truth(
                image_path, split, names
            )

        print(
            f"[{index}/{len(images)}] {image_path.name} "
            f"- {elapsed_ms:.1f} ms"
        )

    average_ms = float(np.mean(speeds))
    speed_info = {
        "mean_ms_per_image": average_ms,
        "fps": 1000 / average_ms if average_ms > 0 else 0,
        "device": args.device,
    }

    if args.mode == "preview":
        print("\nPreview selesai.")
        print(f"Hasil gambar: {output_dir}")
        print("Belum menghitung metrik evaluasi UAS.")
        return

    overall, per_class = evaluate(
        gts, predictions, names, args.conf
    )

    errors = collect_errors(gts, predictions, args.conf)

    save_failure_examples(
        images, gts, predictions, errors, names, output_dir
    )

    write_csv(
        output_dir / "metrik_per_kelas.csv",
        per_class,
        list(per_class[0].keys()),
    )

    write_csv(
        output_dir / "daftar_kesalahan.csv",
        errors,
        ["image", "type", "class_id", "details"],
    )

    write_csv(
        output_dir / "prediksi_m0.csv",
        [
            {
                "image": p["image"],
                "coco_label": p["coco_label"],
                "target_id": p["target_id"],
                "confidence": p["confidence"],
                "xyxy": json.dumps(p["box"]),
            }
            for p in predictions
        ],
        [
            "image", "coco_label", "target_id",
            "confidence", "xyxy",
        ],
    )

    report = {
        "model": str(weights),
        "ultralytics_version": ultralytics.__version__,
        "number_of_images": len(images),
        "confidence_threshold": args.conf,
        "mapping": mapping,
        "overall": overall,
        "per_class": per_class,
        "inference": speed_info,
        "note": (
            "Metrik berbasis pemetaan kelas COCO ke target. "
            "Kelas tanpa padanan tidak menghasilkan prediksi "
            "target. AP dihitung dengan interpolasi 101 titik."
        ),
    }

    (output_dir / "hasil_m0.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print("\n=== HASIL EVALUASI M0 ===")
    for metric in ("precision", "recall", "mAP50", "mAP50_95"):
        value = overall[metric]
        print(
            f"{metric}: "
            f"{value:.4f}" if value is not None
            else f"{metric}: N/A"
        )

    print(f"Inference rata-rata: {average_ms:.2f} ms/gambar")
    print(f"Hasil disimpan di: {output_dir}")


if __name__ == "__main__":
    main()
