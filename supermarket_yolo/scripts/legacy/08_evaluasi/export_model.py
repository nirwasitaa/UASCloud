"""Export model .pt ke format deployment (ONNX, TensorRT, TFLite, OpenVINO, ...).

Contoh:
    python export_model.py --model model_final/detektor_v1.pt --format onnx --imgsz 960
    python export_model.py --model model_final/detektor_v1.pt --format tflite
Setelah export, ULANGI evaluasi pada model hasil export agar yakin akurasinya tidak turun:
    python evaluasi_gate.py ... (atau model.val dengan model hasil export)
Catatan: format 'engine' (TensorRT) harus dijalankan di perangkat NVIDIA tujuan.
"""
import argparse

from ultralytics import YOLO

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--format", default="onnx", help="onnx | engine | tflite | openvino | torchscript | ...")
ap.add_argument("--imgsz", type=int, default=640)
ap.add_argument("--half", action="store_true", help="FP16 (GPU), lebih cepat, akurasi bisa turun sedikit")
ap.add_argument("--int8", action="store_true", help="kuantisasi INT8, ukur ulang akurasi!")
args = ap.parse_args()

hasil = YOLO(args.model).export(format=args.format, imgsz=args.imgsz,
                                half=args.half, int8=args.int8)
print("Model hasil export:", hasil)
