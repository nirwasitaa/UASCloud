
from pathlib import Path
import csv
import yaml
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent.parent
OUTPUT = ROOT / "outputs/evaluasi_akhir"
OUTPUT.mkdir(parents=True, exist_ok=True)

# Semua model dievaluasi pada test yang sama.
MODELS = {
    "M1_seed42": "runs/uas/m1_seed42/weights/best.pt",
    "M1_seed123": "runs/uas/m1_seed123/weights/best.pt",
    "M2_data": "runs/uas/m2_data_seed42/weights/best.pt",
    "M2_imgsz": "runs/uas/m2_imgsz_seed42/weights/best.pt",
    "M2_aug": "runs/uas/m2_aug_seed42/weights/best.pt",
}

# Gunakan path dataset absolut supaya tidak
# salah membaca folder saat evaluasi.
with (ROOT / "data.yaml").open(
    encoding="utf-8"
) as f:
    data = yaml.safe_load(f)

data["path"] = str((ROOT / "dataset").resolve())
data["train"] = "images/train"
data["val"] = "images/val"
data["test"] = "images/test"

evaluation_yaml = OUTPUT / "data_test.yaml"

with evaluation_yaml.open(
    "w", encoding="utf-8"
) as f:
    yaml.safe_dump(
        data, f, sort_keys=False, allow_unicode=True
    )

class_names = data["names"]
if isinstance(class_names, list):
    class_names = dict(enumerate(class_names))

class_names = {
    int(k): v for k, v in class_names.items()
}

overall = []
per_class = []

for model_name, relative_path in MODELS.items():
    model_path = ROOT / relative_path

    if not model_path.is_file():
        raise FileNotFoundError(
            f"Model tidak ditemukan: {model_path}"
        )

    print(f"\n=== EVALUASI {model_name} ===")

    model = YOLO(str(model_path))

    model_classes = {
        int(k): v for k, v in model.names.items()
    }

    if model_classes != class_names:
        raise ValueError(
            f"Urutan kelas tidak sesuai: {model_name}"
        )

    metrics = model.val(
        data=str(evaluation_yaml),
        split="test",
        imgsz=640,
        batch=2,
        device="cpu",
        workers=0,
        plots=True,
        project=str(OUTPUT),
        name=model_name,
        exist_ok=True,
        verbose=True,
    )

    overall.append({
        "model": model_name,
        "precision": float(metrics.box.mp),
        "recall": float(metrics.box.mr),
        "mAP50": float(metrics.box.map50),
        "mAP50_95": float(metrics.box.map),
        "size_mb": round(
            model_path.stat().st_size / (1024 ** 2), 2
        ),
        "inference_ms": metrics.speed.get(
            "inference", ""
        ),
    })

    for index, class_id in enumerate(
        metrics.box.ap_class_index
    ):
        class_id = int(class_id)

        per_class.append({
            "model": model_name,
            "class_id": class_id,
            "class_name": class_names[class_id],
            "precision": float(metrics.box.p[index]),
            "recall": float(metrics.box.r[index]),
            "mAP50": float(metrics.box.ap50[index]),
            "mAP50_95": float(metrics.box.ap[index]),
        })

    # Simpan secara bertahap agar hasil yang
    # sudah dihitung tidak hilang.
    with (OUTPUT / "perbandingan_model.csv").open(
        "w", newline="", encoding="utf-8"
    ) as f:
        writer = csv.DictWriter(
            f, fieldnames=overall[0].keys()
        )
        writer.writeheader()
        writer.writerows(overall)

    with (OUTPUT / "metrik_per_kelas.csv").open(
        "w", newline="", encoding="utf-8"
    ) as f:
        writer = csv.DictWriter(
            f, fieldnames=per_class[0].keys()
        )
        writer.writeheader()
        writer.writerows(per_class)

    print(f"SELESAI: {model_name}")
    print("Precision:", metrics.box.mp)
    print("Recall:", metrics.box.mr)
    print("mAP50:", metrics.box.map50)
    print("mAP50-95:", metrics.box.map)

print("\n=== EVALUASI SELESAI ===")
print("Hasil:", OUTPUT)
print("CSV: perbandingan_model.csv")
print("CSV: metrik_per_kelas.csv")
