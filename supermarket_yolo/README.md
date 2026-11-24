# UAS Object Detection Supermarket — Tahap 1: Dataset Audit

## Persiapan VS Code

```bash
cd supermarket_yolo
python3 -m venv .venv
source .venv/bin/activate         # macOS/Linux
# .venv\\Scripts\\activate        # Windows PowerShell
python -m pip install --upgrade pip
pip install -r requirements.txt
python scripts/periksa_dataset.py
```

Jika hanya mau menguji skrip audit tanpa instalasi YOLO/Streamlit terlebih dahulu:
`pip install Pillow PyYAML`.

Pilih interpreter `.venv` di VS Code (Python: Select Interpreter).

## Format dataset

- `dataset/images/{train,val,test}/nama.jpg`
- `dataset/labels/{train,val,test}/nama.txt`
- Tiap baris `.txt`: `class_id x_center y_center width height`, semua koordinat 0..1; contoh: `0 0.50 0.50 0.20 0.40`.
- Gambar background sengaja tanpa objek: file label boleh kosong atau tidak ada. Tandai `is_background=1` di metadata untuk memisahkannya dari label yang terlupa.
- `dataset/images/demo/` harus dari sesi terpisah, tidak masuk `data.yaml`. Sebagai alternatif, simpan video 60–120 detik di `dataset/videos/demo/` dan catat di metadata dengan `split=demo` (tidak masuk data.yaml).
- `data.yaml` di root proyek: jangan pindahkan tanpa menyesuaikan path.

## Metadata dan pencegahan data leakage

Isi `dataset/metadata.csv` satu baris per gambar, misalnya:

```csv
image_path,split,session_id,capture_date,location_id,source_id,is_background
dataset/images/train/air_001.jpg,train,sesi_A,2026-11-01,swalayan_A,video_A,0
dataset/images/train/rak_kosong_001.jpg,train,sesi_A,2026-11-01,swalayan_A,video_A,1
dataset/images/test/air_151.jpg,test,sesi_C,2026-11-12,swalayan_B,video_C,0
dataset/images/demo/demo_001.jpg,demo,sesi_D,2026-11-20,swalayan_C,foto_D,0
```

`session_id`: satu kegiatan/sesi pengambilan gambar. `source_id`: identitas video asli atau seri foto burst. Seluruh frame satu video/seri foto **wajib hanya berada di satu split**. Bagilah per *group session/source*, jangan acak frame. Ambil **150 gambar test terlabel primer** dari sesi terpisah; buat **30 gambar demo** dari sesi baru (atau video 1–2 menit, bila video digunakan, periksa sumber video secara manual). Test/demo dilarang digunakan untuk melatih, memilih hyperparameter, atau menambah anotasi training.

Audit bisa menemukan salinan identik, gambar yang sangat mirip, reuse session/source, dan kemungkinan tumpang tindih tanggal/lokasi. Ini bukan bukti matematis bebas leakage; review manual tetap diperlukan.

## Jalankan audit

```bash
python scripts/periksa_dataset.py
python scripts/periksa_dataset.py --require-metadata
python scripts/periksa_dataset.py --near-threshold 4
python scripts/periksa_dataset.py --no-near-duplicates
```

Hasil:
- `outputs/dataset_report.json`
- `outputs/dataset_issues.csv`

Exit code `2` jika terdapat `ERROR` dan `0` jika tidak (meskipun ada `WARN`). Pada awal proyek, folder kosong, jumlah test belum 150, dan metadata kosong akan memunculkan WARNING yang normal.

## Catatan M0

`config/m0_coco_mapping.yaml` berisi COCO proxy `botol_air_mineral -> bottle (39)`, sementara kelas kemasan lain tidak punya padanan COCO yang layak. Jangan menyamakan evaluasi M0 via proxy dengan evaluasi 5 kelas hasil fine-tuning M1/M2. Keputusan metrik fair comparison akan diimplementasikan saat tahap evaluasi M0/M1/M2.

## Harga

`config/harga_kategori.yaml` berisi estimasi ilustratif per kategori, perlu diperbarui sesuai data observasi harga produk. Tidak diturunkan dari gambar, barcode, atau merek.
