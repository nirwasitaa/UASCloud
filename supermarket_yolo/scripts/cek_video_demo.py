
from pathlib import Path
import cv2

ROOT = Path(__file__).resolve().parent.parent
VIDEO_DIR = ROOT / "dataset/videos/demo"

videos = sorted(VIDEO_DIR.glob("*.mp4"))

total_duration = 0

print("\n=== PEMERIKSAAN VIDEO DEMO ===")

for video in videos:
    cap = cv2.VideoCapture(str(video))

    if not cap.isOpened():
        print(f"{video.name}: GAGAL DIBACA")
        continue

    fps = cap.get(cv2.CAP_PROP_FPS)
    frames = cap.get(cv2.CAP_PROP_FRAME_COUNT)

    duration = frames / fps if fps > 0 else 0
    total_duration += duration

    print(f"{video.name}: {duration:.2f} detik")

    cap.release()

print("\nJumlah video:", len(videos))
print(f"Total durasi: {total_duration:.2f} detik")
print(f"Total durasi: {total_duration / 60:.2f} menit")
