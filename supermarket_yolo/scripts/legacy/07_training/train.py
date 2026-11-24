"""Training YOLO (Ultralytics) dengan argumen baris perintah.

Baseline (mulai dari sini):
    python train.py --data /content/dataset/data.yaml --name baseline_s_640

Perbaikan satu per satu (ubah SATU hal per percobaan):
    python train.py --data ... --name s_960      --imgsz 960 --batch 8
    python train.py --data ... --name s_aug      --hsv-v 0.6 --degrees 10 --fliplr 0.0 --mixup 0.1
    python train.py --data ... --name m_640      --model yolo26m.pt
    python train.py --data ... --name s_freeze   --freeze 10 --cos-lr
    python train.py --data ... --name s_lanjut   --model runs/detect/baseline_s_640/weights/best.pt --lr0 0.002

Melanjutkan training yang terputus:
    python train.py --resume runs/detect/baseline_s_640/weights/last.pt

Argumen yang tidak diisi memakai nilai bawaan Ultralytics.
Daftar lengkap argumen: https://docs.ultralytics.com/modes/train/
"""
import argparse

from ultralytics import YOLO

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="yolo26s.pt", help="bobot awal: yolo26n/s/m/l/x.pt atau best.pt lama")
ap.add_argument("--data", help="path data.yaml")
ap.add_argument("--name", default="exp")
ap.add_argument("--project", default="runs/detect", help="folder keluaran (di Colab: path Google Drive)")
ap.add_argument("--epochs", type=int, default=100)
ap.add_argument("--imgsz", type=int, default=640)
ap.add_argument("--batch", type=int, default=16, help="-1 = otomatis")
ap.add_argument("--patience", type=int, default=30)
ap.add_argument("--device", default=None, help="0 = GPU pertama, cpu = CPU")
ap.add_argument("--workers", type=int, default=2)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--cache", default=None, help="ram / disk (percepat training)")
ap.add_argument("--resume", help="path last.pt untuk melanjutkan training")
# opsional: hanya dikirim bila diisi
ap.add_argument("--freeze", type=int)
ap.add_argument("--cos-lr", action="store_true")
ap.add_argument("--lr0", type=float)
ap.add_argument("--hsv-h", type=float)
ap.add_argument("--hsv-s", type=float)
ap.add_argument("--hsv-v", type=float)
ap.add_argument("--degrees", type=float)
ap.add_argument("--translate", type=float)
ap.add_argument("--scale", type=float)
ap.add_argument("--fliplr", type=float)
ap.add_argument("--mosaic", type=float)
ap.add_argument("--mixup", type=float)
ap.add_argument("--close-mosaic", type=int)
args = ap.parse_args()

if args.resume:
    YOLO(args.resume).train(resume=True)
    raise SystemExit

if not args.data:
    ap.error("--data wajib diisi (kecuali --resume)")

kwargs = dict(data=args.data, epochs=args.epochs, imgsz=args.imgsz, batch=args.batch,
              patience=args.patience, workers=args.workers, seed=args.seed,
              project=args.project, name=args.name)
if args.device is not None:
    kwargs["device"] = int(args.device) if args.device.isdigit() else args.device
if args.cache:
    kwargs["cache"] = args.cache
for k in ["freeze", "lr0", "hsv_h", "hsv_s", "hsv_v", "degrees", "translate", "scale",
          "fliplr", "mosaic", "mixup", "close_mosaic"]:
    v = getattr(args, k)
    if v is not None:
        kwargs[k] = v
if args.cos_lr:
    kwargs["cos_lr"] = True

print("Konfigurasi training:", kwargs)
model = YOLO(args.model)
model.train(**kwargs)
print(f"\nSelesai. Bobot terbaik: {args.project}/{args.name}/weights/best.pt")
