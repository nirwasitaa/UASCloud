"""Tahap 1 - Dasar citra digital: piksel, color space, crop, resize, gambar.

Jalankan:  python 01_dasar_citra.py [path_gambar]
Hasil disimpan di folder hasil/.
"""
import sys

import cv2
import numpy as np

from utils import muat_gambar, simpan_grid

img = muat_gambar(sys.argv[1] if len(sys.argv) > 1 else "foto.jpg")
tinggi, lebar = img.shape[:2]

print("shape :", img.shape)               # (tinggi, lebar, 3)
print("dtype :", img.dtype)               # uint8
print("piksel (y=100, x=50) [B G R]:", img[100, 50])
print("rata-rata B,G,R:", img.mean(axis=(0, 1)).round(1))

# --- Color space
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
b, g, r = cv2.split(img)
simpan_grid("01_colorspace", img, gray, hsv, judul=["BGR asli", "Grayscale", "HSV (tampil sbg BGR)"])

# --- Crop, resize, rotate, flip
crop = img[50:250, 100:400]                          # [y1:y2, x1:x2]
kecil = cv2.resize(img, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
besar = cv2.resize(img, (800, 600), interpolation=cv2.INTER_LINEAR)
M = cv2.getRotationMatrix2D((lebar // 2, tinggi // 2), 30, 1.0)
putar = cv2.warpAffine(img, M, (lebar, tinggi))
flip_h = cv2.flip(img, 1)
simpan_grid("01_transformasi", crop, kecil, putar, flip_h,
            judul=["Crop", "Resize 50%", "Rotate 30", "Flip H"], ukuran=(16, 4))

# --- Menggambar
canvas = img.copy()
cv2.rectangle(canvas, (50, 50), (250, 200), (0, 255, 0), 2)
cv2.circle(canvas, (300, 150), 40, (0, 0, 255), -1)
cv2.line(canvas, (0, 0), (lebar, tinggi), (255, 0, 0), 2)
cv2.putText(canvas, "Halo CV", (60, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
cv2.imwrite("hasil/01_gambar.jpg", canvas, [cv2.IMWRITE_JPEG_QUALITY, 90])
print("[simpan] hasil/01_gambar.jpg")

# --- Latihan: ubah gambar menjadi array dan kembali
arr = np.asarray(img)
print("Latihan: coba buat negatif gambar ->", (255 - arr).shape)
