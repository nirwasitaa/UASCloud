"""Tahap 3 - Morfologi, kontur, template matching, ORB, Haar cascade, webcam.

Jalankan:
    python 03_morfologi_kontur_fitur.py [path_gambar]
    python 03_morfologi_kontur_fitur.py [path_gambar] --webcam   # tambah demo webcam (butuh layar)
"""
import argparse

import cv2
import numpy as np

from utils import muat_gambar, simpan_grid

ap = argparse.ArgumentParser()
ap.add_argument("gambar", nargs="?", default="foto.jpg")
ap.add_argument("--webcam", action="store_true", help="jalankan demo tepi realtime dari webcam")
args = ap.parse_args()

img = muat_gambar(args.gambar)
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

# --- Morfologi
k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
_, biner = cv2.threshold(cv2.GaussianBlur(gray, (5, 5), 0), 0, 255,
                         cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
erosi = cv2.erode(biner, k)
dilasi = cv2.dilate(biner, k)
opening = cv2.morphologyEx(biner, cv2.MORPH_OPEN, k)
closing = cv2.morphologyEx(biner, cv2.MORPH_CLOSE, k)
simpan_grid("03_morfologi", biner, erosi, dilasi, opening, closing,
            judul=["Biner", "Erosi", "Dilasi", "Opening", "Closing"], ukuran=(20, 4))

# --- Kontur: hitung & ukur objek
contours, _ = cv2.findContours(opening, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
hasil = img.copy()
n = 0
for c in contours:
    luas = cv2.contourArea(c)
    if luas < 500:
        continue
    n += 1
    x, y, w, h = cv2.boundingRect(c)
    cv2.rectangle(hasil, (x, y), (x + w, y + h), (0, 255, 0), 2)
    cv2.putText(hasil, f"#{n} A={int(luas)}", (x, max(y - 5, 12)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 120, 0), 1)
print("Jumlah objek (kontur):", n)
simpan_grid("03_kontur", hasil, judul=[f"{n} objek"], ukuran=(8, 6))

# --- Template matching (template diambil dari gambar sendiri)
h_img, w_img = img.shape[:2]
y1, x1 = h_img // 4, w_img // 4
template = img[y1:y1 + 100, x1:x1 + 100]
res = cv2.matchTemplate(img, template, cv2.TM_CCOEFF_NORMED)
_, skor, _, lokasi = cv2.minMaxLoc(res)
print("Skor template matching:", round(float(skor), 3), "di", lokasi)
tm = img.copy()
cv2.rectangle(tm, lokasi, (lokasi[0] + 100, lokasi[1] + 100), (0, 0, 255), 2)
simpan_grid("03_template", template, tm, judul=["Template", "Ditemukan"], ukuran=(10, 4))

# --- ORB: cocokkan gambar dengan versi yang diputar & diperkecil
M = cv2.getRotationMatrix2D((w_img // 2, h_img // 2), 25, 0.8)
img2 = cv2.warpAffine(img, M, (w_img, h_img))
orb = cv2.ORB_create(nfeatures=1000)
k1, d1 = orb.detectAndCompute(gray, None)
k2, d2 = orb.detectAndCompute(cv2.cvtColor(img2, cv2.COLOR_BGR2GRAY), None)
if d1 is not None and d2 is not None:
    bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
    matches = sorted(bf.match(d1, d2), key=lambda m: m.distance)
    vis = cv2.drawMatches(img, k1, img2, k2, matches[:40], None,
                          flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)
    simpan_grid("03_orb", vis, judul=[f"ORB: {len(matches)} kecocokan"], ukuran=(14, 6))
else:
    print("ORB: titik kunci tidak cukup pada gambar ini.")

# --- Haar cascade wajah
try:
    path_haar = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
except AttributeError:                      # sebagian build OpenCV tidak menyertakan cv2.data
    path_haar = "haarcascade_frontalface_default.xml"
fc = cv2.CascadeClassifier(path_haar)
if fc.empty():
    print("Haar cascade dilewati: file model tidak ditemukan di instalasi OpenCV Anda.\n"
          "Unduh haarcascade_frontalface_default.xml dari repo OpenCV (folder data/haarcascades) "
          "dan letakkan di folder ini.")
else:
    wajah = fc.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(40, 40))
    hw = img.copy()
    for (x, y, w, h) in wajah:
        cv2.rectangle(hw, (x, y), (x + w, y + h), (255, 0, 0), 2)
    print("Wajah terdeteksi (Haar):", len(wajah))
    simpan_grid("03_haar", hw, judul=[f"{len(wajah)} wajah"], ukuran=(8, 6))

# --- Webcam (opsional)
if args.webcam:
    cap = cv2.VideoCapture(0)
    while cap.isOpened():
        ok, frame = cap.read()
        if not ok:
            break
        tepi = cv2.Canny(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), 80, 160)
        cv2.imshow("Tepi (q = keluar)", tepi)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
    cap.release()
    cv2.destroyAllWindows()
