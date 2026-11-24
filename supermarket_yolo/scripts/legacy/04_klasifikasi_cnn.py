"""Tahap 4 - Klasifikasi gambar dengan CNN (transfer learning ResNet18, PyTorch).

Struktur data:
    data_klasifikasi/
      train/kelasA/*.jpg  train/kelasB/*.jpg
      val/kelasA/*.jpg    val/kelasB/*.jpg

Latih:
    python 04_klasifikasi_cnn.py --data data_klasifikasi --epochs 10 --out resnet18_kelas.pt
Prediksi satu gambar:
    python 04_klasifikasi_cnn.py --prediksi uji.jpg --out resnet18_kelas.pt
"""
import argparse

import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader
from torchvision import datasets, models, transforms

ap = argparse.ArgumentParser()
ap.add_argument("--data", default="data_klasifikasi")
ap.add_argument("--epochs", type=int, default=10)
ap.add_argument("--batch", type=int, default=32)
ap.add_argument("--lr", type=float, default=1e-3)
ap.add_argument("--workers", type=int, default=0, help="0 paling aman di Windows")
ap.add_argument("--out", default="resnet18_kelas.pt")
ap.add_argument("--prediksi", help="path gambar untuk diprediksi (mode inference)")
args = ap.parse_args()

perangkat = "cuda" if torch.cuda.is_available() else "cpu"
norm = transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])  # statistik ImageNet
tf_val = transforms.Compose([transforms.Resize(256), transforms.CenterCrop(224),
                             transforms.ToTensor(), norm])


def buat_model(jumlah_kelas: int) -> nn.Module:
    m = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    for p in m.parameters():
        p.requires_grad = False                     # bekukan backbone
    m.fc = nn.Linear(m.fc.in_features, jumlah_kelas)
    return m


# ------------------------------------------------------------------ prediksi
if args.prediksi:
    ckpt = torch.load(args.out, map_location=perangkat)
    kelas = ckpt["kelas"]
    model = buat_model(len(kelas)).to(perangkat)
    model.load_state_dict(ckpt["state"])
    model.eval()
    x = tf_val(Image.open(args.prediksi).convert("RGB")).unsqueeze(0).to(perangkat)
    with torch.no_grad():
        prob = torch.softmax(model(x), dim=1)[0]
    for nama, p in sorted(zip(kelas, prob.tolist()), key=lambda t: -t[1]):
        print(f"{nama:20s} {p:.2%}")
    raise SystemExit

# ------------------------------------------------------------------ training
tf_train = transforms.Compose([
    transforms.RandomResizedCrop(224, scale=(0.7, 1.0)),
    transforms.RandomHorizontalFlip(),
    transforms.ColorJitter(0.2, 0.2, 0.2),
    transforms.ToTensor(), norm])

ds_train = datasets.ImageFolder(f"{args.data}/train", tf_train)
ds_val = datasets.ImageFolder(f"{args.data}/val", tf_val)
dl_train = DataLoader(ds_train, batch_size=args.batch, shuffle=True, num_workers=args.workers)
dl_val = DataLoader(ds_val, batch_size=args.batch, shuffle=False, num_workers=args.workers)
kelas = ds_train.classes
print("Kelas:", kelas, "| perangkat:", perangkat)

model = buat_model(len(kelas)).to(perangkat)
loss_fn = nn.CrossEntropyLoss()
opt = torch.optim.Adam(model.fc.parameters(), lr=args.lr)


def jalankan(dl, latih: bool):
    model.train(latih)
    total = benar = 0
    rugi = 0.0
    with torch.set_grad_enabled(latih):
        for x, y in dl:
            x, y = x.to(perangkat), y.to(perangkat)
            out = model(x)
            loss = loss_fn(out, y)
            if latih:
                opt.zero_grad()
                loss.backward()
                opt.step()
            rugi += loss.item() * len(y)
            benar += (out.argmax(1) == y).sum().item()
            total += len(y)
    return rugi / total, benar / total


terbaik = 0.0
for ep in range(args.epochs):
    _, a_tr = jalankan(dl_train, True)
    l_va, a_va = jalankan(dl_val, False)
    print(f"Epoch {ep + 1:2d} | train acc {a_tr:.3f} | val acc {a_va:.3f} | val loss {l_va:.3f}")
    if a_va >= terbaik:
        terbaik = a_va
        torch.save({"state": model.state_dict(), "kelas": kelas}, args.out)

print(f"Selesai. Model terbaik (val acc {terbaik:.3f}) tersimpan di {args.out}")
