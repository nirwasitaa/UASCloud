"""Tahap 5 - Inference YOLO pada gambar, folder, video, webcam, dan tracking.

Contoh:
    python 05_yolo_inference.py --sumber foto.jpg
    python 05_yolo_inference.py --sumber folder_gambar/ --conf 0.3
    python 05_yolo_inference.py --sumber video.mp4
    python 05_yolo_inference.py --sumber 0                      # webcam (butuh layar)
    python 05_yolo_inference.py --sumber video.mp4 --track
    python 05_yolo_inference.py --sumber jalan.jpg --kelas 0 2  # hanya orang & mobil (COCO)
    python 05_yolo_inference.py --model runs/detect/s_960/weights/best.pt --sumber uji.jpg
"""
import argparse
import time
from collections import Counter

import cv2
from ultralytics import YOLO

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="yolo26n.pt", help="yolo26n.pt (COCO) atau best.pt milik Anda")
ap.add_argument("--sumber", default="https://ultralytics.com/images/bus.jpg",
                help="gambar / folder / video / URL / angka kamera (0)")
ap.add_argument("--conf", type=float, default=0.25)
ap.add_argument("--iou", type=float, default=0.7)
ap.add_argument("--imgsz", type=int, default=640)
ap.add_argument("--kelas", type=int, nargs="*", help="batasi ke id kelas tertentu")
ap.add_argument("--track", action="store_true", help="aktifkan tracking (ID objek tetap)")
args = ap.parse_args()

model = YOLO(args.model)
print("Kelas model:", model.names)

if args.sumber.isdigit():                              # ---- webcam
    cap = cv2.VideoCapture(int(args.sumber))
    while cap.isOpened():
        ok, frame = cap.read()
        if not ok:
            break
        t0 = time.time()
        r = model.predict(frame, conf=args.conf, iou=args.iou, imgsz=args.imgsz,
                          classes=args.kelas, verbose=False)[0]
        vis = r.plot()
        cv2.putText(vis, f"FPS {1 / (time.time() - t0):.1f}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        cv2.imshow("YOLO (q = keluar)", vis)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
    cap.release()
    cv2.destroyAllWindows()

elif args.track:                                       # ---- tracking
    for r in model.track(args.sumber, stream=True, persist=True, conf=args.conf,
                         classes=args.kelas):
        ids = [int(i) for i in r.boxes.id] if r.boxes.id is not None else []
        print("ID aktif:", ids)

else:                                                  # ---- gambar / folder / video
    hasil = model.predict(args.sumber, conf=args.conf, iou=args.iou, imgsz=args.imgsz,
                          classes=args.kelas, save=True)
    for r in hasil:
        hitung = Counter(r.names[int(c)] for c in r.boxes.cls)
        print(r.path, "->", dict(hitung) or "tidak ada deteksi")
    print("Hasil disimpan di:", hasil[0].save_dir if hasil else "-")
