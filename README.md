# Face Emotion Detection

Klasifikasi 7 emosi dari wajah (Angry, Disgust, Fear, Happy, Neutral, Sad, Surprise) dengan EfficientNet-B0.
Alur trainingnya diport ke PyTorch dari [EmotiEffLib](https://github.com/sb-ai-lab/EmotiEffLib).
Model hasil training bisa dipakai untuk foto maupun webcam.

## Hasil

| Model | Data latih | Data test | Akurasi | Macro-F1 |
|---|---|---|---|---|
| `emotions_rafdb.pt` | RAF-DB (berwarna) | RAF-DB, 3.068 gambar | **70,8%** | 0,62 |
| `emotions_fer2013.pt` | FER2013 (hitam-putih) | FER2013, 3.589 gambar | **64,8%** | 0,59 |

Dua angka itu tidak bisa dibandingkan langsung karena data test-nya berbeda. Pada data test RAF-DB yang sama,
model FER2013 hanya mencapai 61,2% (macro-F1 0,49).

Keduanya dilatih dengan bobot awal ImageNet, batch 16, 3 epoch hanya *head* lalu 6 epoch semua layer.
Pada training RAF-DB, akurasi validasi masih naik di epoch terakhir, jadi hasilnya kemungkinan masih bisa ditingkatkan.
Kelas terlemah: Fear (RAF-DB) dan Disgust (FER2013).

## Struktur folder

```
notebooks/
  face_emotion.ipynb           training dan evaluasi (kedua dataset)
src/predict.py                 prediksi dari foto atau webcam
data/raw/                      unduhan asli: fer2013/, rafdb/
data/processed/                gambar siap training, dibuat oleh notebook
models/                        model hasil training (.pt)
outputs/                       foto hasil prediksi
requirements.txt
```

`data/`, `models/` dan `outputs/` tidak masuk git. Setelah clone, unduh data dan latih modelnya dulu.

## 1. Instalasi

Diuji di Windows 11, Python 3.14, GPU RTX 3050 4 GB.

Kalau punya GPU NVIDIA, pasang torch versi CUDA **lebih dulu** (tanpa ini, di Windows yang terpasang versi CPU):

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu132
pip install -r requirements.txt
python -c "import torch; print(torch.cuda.is_available())"   # harus True
```

Kalau torch versi CPU sudah terlanjur terpasang, pip tidak menggantinya otomatis. Jalankan
`pip uninstall torch torchvision`, lalu ulangi perintah di atas.

## 2. Data

Jalankan perintah dari folder utama project. Di PowerShell, ketik `curl.exe`, bukan `curl`.

### RAF-DB

Wajah 100×100 berwarna, 12.271 train dan 3.068 test.

```bash
curl.exe -L --create-dirs -o data/raw/rafdb/train-00000-of-00001.parquet https://huggingface.co/datasets/elipaluma/RAF-DB_Kaggle/resolve/main/data/train-00000-of-00001.parquet
curl.exe -L --create-dirs -o data/raw/rafdb/test-00000-of-00001.parquet https://huggingface.co/datasets/elipaluma/RAF-DB_Kaggle/resolve/main/data/test-00000-of-00001.parquet
```

> **Perhatian:** ini salinan **tidak resmi** ([elipaluma/RAF-DB_Kaggle](https://huggingface.co/datasets/elipaluma/RAF-DB_Kaggle)),
> tanpa keterangan lisensi. RAF-DB hanya untuk keperluan non-komersial, dan akses resminya diminta ke
> [pembuatnya](http://www.whdeng.cn/raf/model1.html).
> Kutip: Li, Deng, Du, *Reliable Crowdsourcing and Deep Locality-Preserving Learning for Expression Recognition
> in the Wild*, CVPR 2017.

RAF-DB tidak punya data validasi, jadi 10% data train (per kelas) dipakai sebagai validasi.

### FER2013

Wajah 48×48 hitam-putih, 28.709 train, 3.589 validasi, 3.589 test. Sumber:
[chitradrishti/fer2013](https://huggingface.co/datasets/chitradrishti/fer2013) (MIT).

```bash
curl.exe -L --create-dirs -o data/raw/fer2013/fer2013.csv.zip https://huggingface.co/datasets/chitradrishti/fer2013/resolve/main/fer2013.csv.zip
python -m zipfile -e data/raw/fer2013/fer2013.csv.zip data/raw/fer2013
```

File CSV-nya berisi piksel tiap foto dalam bentuk angka. Notebook yang mengubahnya menjadi gambar.

## 3. Training

Buka [notebooks/face_emotion.ipynb](notebooks/face_emotion.ipynb) di VS Code (pilih kernel Python
yang sudah terpasang torch), atur sel konfigurasi, lalu *Run All*.

| Setelan | Arti |
|---|---|
| `DATASET` | `"rafdb"` atau `"fer2013"`. **Periksa sebelum menjalankan.** |
| `TRAIN` | `True` untuk training; `False` hanya menampilkan data dan mengevaluasi model yang ada |
| `BATCH_SIZE` | turunkan jika muncul *CUDA out of memory* |
| `EPOCHS` | (epoch *head*, epoch semua layer) |
| `RUN_FACES` | `True` untuk tahap 1 (lihat di bawah) |

Model disimpan ke `models/emotions_<DATASET>.pt`. Training dengan `DATASET` yang sama akan menimpa file sebelumnya.

## 4. Pakai modelnya

```bash
python src/predict.py --webcam                  # tekan q atau Esc untuk keluar
python src/predict.py foto.jpg                  # hasil disimpan ke outputs/hasil_foto.jpg
python src/predict.py --webcam --camera 1       # webcam lain
python src/predict.py foto.jpg --model models/emotions_fer2013.pt
```

Tanpa `--model`, yang dipakai `models/emotions_rafdb.pt`, atau `models/emotions_fer2013.pt` jika itu belum ada.
Model FER2013 menilai wajah dalam hitam-putih, model RAF-DB dalam warna; skrip menyesuaikan sendiri.

Deteksi wajah memakai Haar cascade OpenCV, paling baik untuk wajah menghadap depan dengan cahaya cukup.
Kalau tidak ada wajah terdeteksi pada foto, seluruh gambar dianggap wajah.

## Dasar project

| Tahap | Notebook acuan (EmotiEffLib) | Dataset di sini | Hasil |
|---|---|---|---|
| 1. `faces` (opsional) | `train_faces_torch.ipynb` | VGGFace2 (identitas) | backbone fitur wajah |
| 2. `emotions` | `affectnet/train_emotions-pytorch.ipynb` | RAF-DB atau FER2013 (pengganti AffectNet) | model emosi |

Perbedaan dengan acuan:

- Adam biasa, bukan `RobustOptimizer` (SAM): lebih cepat, akurasi sedikit di bawah.
- Foto VGGFace2 hanya di-resize (sudah berupa crop wajah), tanpa detektor MTCNN.
- Checkpoint berisi `{arch, classes, state_dict, grayscale}`, bukan pickle model utuh.

**Tahap 1 belum pernah dijalankan penuh** di project ini, sehingga angka di atas tidak memakainya. Untuk mencobanya,
setujui syarat di [ProgramComputer/VGGFace2](https://huggingface.co/datasets/ProgramComputer/VGGFace2) (non-komersial),
jalankan `hf auth login`, lalu set `RUN_FACES = True` (mengunduh sekitar 1 GB). Kalau `models/faces.pt` ada,
tahap 2 otomatis memakainya.

AffectNet butuh izin resmi. Fungsi `prepare_affectnet` tersedia di notebook, tetapi belum pernah diuji.
