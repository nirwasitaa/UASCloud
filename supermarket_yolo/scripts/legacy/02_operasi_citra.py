"""Tahap 2 - Threshold, histogram, filter, deteksi tepi, segmentasi warna HSV.

Jalankan:  python 02_operasi_citra.py [path_gambar]
Hasil disimpan di folder hasil/.
"""
import sys

import cv2
import numpy as np
import matplotlib.pyplot as plt

from utils import HASIL, muat_gambar, simpan_grid

img = muat_gambar(sys.argv[1] if len(sys.argv) > 1 else "foto.jpg")
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

# --- Threshold
_, t_manual = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY)
nilai_otsu, t_otsu = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
t_adapt = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                cv2.THRESH_BINARY, 21, 5)
print("Ambang Otsu:", nilai_otsu)
simpan_grid("02_threshold", gray, t_manual, t_otsu, t_adapt,
            judul=["Gray", "Manual 127", "Otsu", "Adaptive"], ukuran=(16, 4))

# --- Histogram dan kontras
hist = cv2.calcHist([gray], [0], None, [256], [0, 256])
plt.figure(figsize=(6, 3)); plt.plot(hist); plt.title("Histogram grayscale")
plt.savefig(HASIL / "02_histogram.png", dpi=110); plt.close()
equ = cv2.equalizeHist(gray)
clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
simpan_grid("02_kontras", gray, equ, clahe, judul=["Asli", "Equalize", "CLAHE"])

# --- Filter
rata = cv2.blur(img, (7, 7))
gauss = cv2.GaussianBlur(img, (7, 7), 0)
median = cv2.medianBlur(img, 7)
bilat = cv2.bilateralFilter(img, 9, 75, 75)
kernel = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]], dtype=np.float32)
tajam = cv2.filter2D(img, -1, kernel)
simpan_grid("02_filter", rata, gauss, median, bilat, tajam,
            judul=["Blur", "Gaussian", "Median", "Bilateral", "Sharpen"], ukuran=(20, 4))

# --- Deteksi tepi
blur = cv2.GaussianBlur(gray, (5, 5), 0)
sx = cv2.Sobel(blur, cv2.CV_64F, 1, 0, ksize=3)
sy = cv2.Sobel(blur, cv2.CV_64F, 0, 1, ksize=3)
sobel = cv2.convertScaleAbs(np.sqrt(sx ** 2 + sy ** 2))
canny = cv2.Canny(blur, 50, 150)
simpan_grid("02_tepi", gray, sobel, canny, judul=["Gray", "Sobel", "Canny"])

# --- Segmentasi warna merah (HSV)
hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
mask1 = cv2.inRange(hsv, (0, 120, 70), (10, 255, 255))
mask2 = cv2.inRange(hsv, (170, 120, 70), (180, 255, 255))
mask = cv2.bitwise_or(mask1, mask2)
hasil = cv2.bitwise_and(img, img, mask=mask)
simpan_grid("02_hsv_merah", img, mask, hasil, judul=["Asli", "Mask merah", "Hasil"])
