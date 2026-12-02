
from pathlib import Path
import argparse
import csv
import json
import hashlib
import ultralytics
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent.parent
RUNS = ROOT / "runs" / "uas"
OUTPUTS = ROOT / "outputs"

PHASES = {
    "m1": {
        "imgsz": 640,
        "degrees": 0.0,
    },
    "m2_data": {
        "imgsz": 640,
        "degrees": 0.0,
    },
    "m2_imgsz": {
        "imgsz": 768,
        "degrees": 0.0,
    },
    "m2_aug": {
        "imgsz": 768,
        "degrees": 8.0,
    },
}


def dataset_fingerprint(data_file):
    """Identitas data untuk membantu audit eksperimen."""
    import yaml

    cfg = yaml.safe_load(data_file.read_text())
    base = Path(cfg.get("path", "dataset"))

    if not base.is_absolute():
        base = (data_file.parent / base).resolve()

    digest = hashlib.sha256()
    counts = {}

    for split in ("train", "val"):
        folder = base / cfg[split]
        images = sorted(
            p for p in folder.rglob("*")
            if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}
        )

        counts[split] = len(images)

        for image in images:
            digest.update(str(image.relative_to(base)).encode())
            label = Path(
                str(image).replace("/images/", "/labels/")
            ).with_suffix(".txt")
            if label.exists():
                digest.update(label.read_bytes())

    return digest.hexdigest(), counts


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=PHASES, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--weights", default="")
    parser.add_argument("--data", default="data.yaml")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    config = PHASES[args.phase]

    data_file = (ROOT / args.data).resolve()
    if not data_file.exists():
        raise FileNotFoundError(data_file)

    fingerprint, counts = dataset_fingerprint(data_file)

    if counts["train"] == 0 or counts["val"] == 0:
        raise ValueError(
            "Training memerlukan train dan validation "
            "berisi gambar berlabel."
        )

    if args.weights:
        weights = (ROOT / args.weights).resolve()
    elif args.phase == "m1":
        weights = ROOT / "models/legacy/yolo26n.pt"
    else:
        raise ValueError(
            "Eksperimen M2 wajib menggunakan --weights "
            "dari model tahap sebelumnya."
        )

    if not weights.exists():
        raise FileNotFoundError(weights)

    name = f"{args.phase}_seed{args.seed}"
    run_dir = RUNS / name

    if run_dir.exists():
        raise FileExistsError(
            f"Run sudah ada: {run_dir}. "
            "Jangan menimpa hasil eksperimen."
        )

    model = YOLO(str(weights))

    model.train(
        data=str(data_file),
        epochs=args.epochs,
        patience=30,
        imgsz=config["imgsz"],
        degrees=config["degrees"],
        batch=args.batch,
        seed=args.seed,
        device=args.device,
        project=str(RUNS),
        name=name,
        exist_ok=False,
        plots=True,
    )

    best = run_dir / "weights/best.pt"
    results_csv = run_dir / "results.csv"

    if not best.exists() or not results_csv.exists():
        raise RuntimeError(
            "Training belum menghasilkan best.pt dan results.csv"
        )

    # Evaluasi hanya pada validation, bukan test.
    validation = YOLO(str(best)).val(
        data=str(data_file),
        split="val",
        imgsz=config["imgsz"],
        device=args.device,
        plots=True,
        project=str(run_dir),
        name="validation_final",
    )

    metrics = {
        "precision": float(validation.box.mp),
        "recall": float(validation.box.mr),
        "mAP50": float(validation.box.map50),
        "mAP50_95": float(validation.box.map),
    }

    record = {
        "phase": args.phase,
        "seed": args.seed,
        "weights_start": str(weights),
        "best_pt": str(best),
        "data": str(data_file),
        "dataset_fingerprint": fingerprint,
        "train_images": counts["train"],
        "val_images": counts["val"],
        "imgsz": config["imgsz"],
        "degrees": config["degrees"],
        "epochs": args.epochs,
        "batch": args.batch,
        "ultralytics": ultralytics.__version__,
        **metrics,
    }

    (run_dir / "experiment.json").write_text(
        json.dumps(record, indent=2),
        encoding="utf-8",
    )

    OUTPUTS.mkdir(exist_ok=True)
    log_path = OUTPUTS / "eksperimen.csv"

    with log_path.open("a", newline="") as file:
        writer = csv.DictWriter(
            file, fieldnames=list(record.keys())
        )
        if file.tell() == 0:
            writer.writeheader()
        writer.writerow(record)

    print("\nTRAINING SELESAI")
    print("Model:", best)
    print("Results:", results_csv)
    print("Validasi:", metrics)


if __name__ == "__main__":
    main()
