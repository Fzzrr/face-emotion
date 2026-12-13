# Face Emotion Detection

Mengenali tujuh emosi dari wajah (Angry, Disgust, Fear, Happy, Neutral, Sad, Surprise) dengan EfficientNet-B0, lewat foto atau webcam. Alur trainingnya mengikuti [EmotiEffLib](https://github.com/sb-ai-lab/EmotiEffLib), ditulis ulang dengan PyTorch.

- [Hasil](#hasil)
- [Instalasi](#instalasi)
- [Dataset](#dataset)
- [Training](#training)
- [Pemakaian](#pemakaian)
- [Struktur folder](#struktur-folder)
- [Acuan](#acuan)

## Hasil

| Model | Data latih dan uji | Akurasi test | Macro-F1 | Kelas terlemah |
|---|---|---|---|---|
| `emotions_rafdb.pt` | RAF-DB, berwarna | 70,8% | 0,62 | Fear |
| `emotions_fer2013.pt` | FER2013, hitam-putih | 64,8% | 0,59 | Disgust |

Kedua angka itu tidak bisa dibandingkan langsung karena data test-nya berbeda. Di data test RAF-DB yang sama, model FER2013 hanya mencapai 61,2% (macro-F1 0,49).

Keduanya dimulai dari bobot ImageNet dengan batch 16: 3 epoch untuk layer klasifikasi, lalu 6 epoch untuk semua layer. Akurasi validasi RAF-DB masih naik di epoch terakhir, jadi kemungkinan masih bisa ditingkatkan.

## Instalasi

Diuji di Windows 11, Python 3.14, GPU RTX 3050 4 GB.

Kalau memakai GPU NVIDIA, pasang torch versi CUDA lebih dulu. Tanpa langkah ini, di Windows yang terpasang versi CPU.

```powershell
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu132
pip install -r requirements.txt
python -c "import torch; print(torch.cuda.is_available())"   # harus True
```

Kalau torch versi CPU sudah terlanjur terpasang, jalankan `pip uninstall torch torchvision` dulu, lalu ulangi perintah di atas.

## Dataset

Dataset tidak disertakan di repo. Unduh dari folder utama project. Di PowerShell, ketik `curl.exe`, bukan `curl`.

### RAF-DB

Wajah berwarna 100×100: 12.271 train dan 3.068 test. Karena tidak ada data validasi, 10% data train tiap kelas dipakai sebagai validasi.

```powershell
curl.exe -L --create-dirs -o data/raw/rafdb/train-00000-of-00001.parquet https://huggingface.co/datasets/elipaluma/RAF-DB_Kaggle/resolve/main/data/train-00000-of-00001.parquet
curl.exe -L --create-dirs -o data/raw/rafdb/test-00000-of-00001.parquet https://huggingface.co/datasets/elipaluma/RAF-DB_Kaggle/resolve/main/data/test-00000-of-00001.parquet
```

> Link di atas adalah salinan tidak resmi ([elipaluma/RAF-DB_Kaggle](https://huggingface.co/datasets/elipaluma/RAF-DB_Kaggle)) tanpa keterangan lisensi. RAF-DB hanya untuk keperluan non-komersial, dan akses resminya diminta ke [pembuat dataset](http://www.whdeng.cn/raf/model1.html).

Sumber: Li, Deng, dan Du, *Reliable Crowdsourcing and Deep Locality-Preserving Learning for Expression Recognition in the Wild*, CVPR 2017.

### FER2013

Wajah hitam-putih 48×48: 28.709 train, 3.589 validasi, dan 3.589 test. Sumber: [chitradrishti/fer2013](https://huggingface.co/datasets/chitradrishti/fer2013) (MIT).

```powershell
curl.exe -L --create-dirs -o data/raw/fer2013/fer2013.csv.zip https://huggingface.co/datasets/chitradrishti/fer2013/resolve/main/fer2013.csv.zip
python -m zipfile -e data/raw/fer2013/fer2013.csv.zip data/raw/fer2013
```

File CSV-nya menyimpan tiap foto sebagai angka piksel. Notebook yang mengubahnya menjadi gambar.

## Training

Buka [notebooks/face_emotion.ipynb](notebooks/face_emotion.ipynb) di VS Code, pilih kernel Python yang sudah terpasang torch, atur sel setelan, lalu Run All.

| Setelan | Arti |
|---|---|
| `DATASET` | `"rafdb"` atau `"fer2013"`. Cek dulu sebelum menjalankan. |
| `TRAIN` | `True` untuk training. `False` hanya menampilkan data dan menguji model yang sudah ada. |
| `BATCH_SIZE` | Kecilkan kalau muncul error CUDA out of memory. |
| `EPOCHS` | Jumlah epoch: (layer klasifikasi, semua layer). |
| `RUN_FACES` | `True` untuk ikut menjalankan tahap VGGFace2. |

Model disimpan ke `models/emotions_<DATASET>.pt` dan menimpa file lama dengan nama yang sama.

### Tahap VGGFace2 (opsional)

Melatih model mengenali identitas wajah sebelum belajar emosi. Tahap ini belum pernah dijalankan penuh di project ini, dan angka di bagian Hasil tidak memakainya.

1. Setujui syarat non-komersial di [ProgramComputer/VGGFace2](https://huggingface.co/datasets/ProgramComputer/VGGFace2).
2. Jalankan `hf auth login`.
3. Set `RUN_FACES = True`. Unduhannya sekitar 1 GB.

Kalau `models/faces.pt` sudah ada, training emosi otomatis memakainya.

## Pemakaian

Model tidak disertakan di repo, jadi jalankan training dulu.

```powershell
python src/predict.py --webcam                  # tekan q atau Esc untuk keluar
python src/predict.py --webcam --camera 1       # pakai webcam lain
python src/predict.py foto.jpg                  # hasil disimpan ke outputs/hasil_foto.jpg
python src/predict.py foto.jpg --model models/emotions_fer2013.pt
```

Tanpa `--model`, yang dipakai `emotions_rafdb.pt`, atau `emotions_fer2013.pt` kalau yang pertama belum ada. Model FER2013 menilai wajah dalam hitam-putih dan model RAF-DB dalam warna. Skrip menyesuaikannya sendiri.

Deteksi wajah memakai Haar cascade OpenCV, paling baik untuk wajah yang menghadap depan dengan cahaya cukup. Kalau tidak ada wajah terdeteksi di foto, seluruh gambar dianggap wajah.

## Struktur folder

```
face-emotion/
├── notebooks/face_emotion.ipynb   training dan evaluasi
├── src/predict.py                 prediksi dari foto atau webcam
├── data/raw/                      unduhan asli
├── data/processed/                gambar siap training (dibuat notebook)
├── models/                        model hasil training
├── outputs/                       foto hasil prediksi
└── requirements.txt
```

Folder `data/`, `models/`, dan `outputs/` tidak masuk git.

## Acuan

| Tahap | Notebook EmotiEffLib | Dataset di project ini |
|---|---|---|
| Identitas wajah (opsional) | `train_faces_torch.ipynb` | VGGFace2 |
| Emosi | `affectnet/train_emotions-pytorch.ipynb` | RAF-DB atau FER2013, pengganti AffectNet |

Perbedaan dengan acuan:

- Optimizer Adam biasa, bukan `RobustOptimizer` (SAM). Lebih cepat, akurasinya sedikit di bawah.
- Foto VGGFace2 hanya di-resize tanpa detektor MTCNN, karena sudah berupa potongan wajah.
- Checkpoint berisi `{arch, classes, state_dict, grayscale}`, bukan objek model utuh.

AffectNet butuh izin resmi. Fungsi `prepare_affectnet` sudah ada di notebook, tetapi belum pernah diuji.
