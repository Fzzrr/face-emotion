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
| `emotions_rafdb.pt` | RAF-DB, berwarna | 80,2% | 0,72 | Disgust |
| `emotions_fer2013.pt` | FER2013, hitam-putih | 64,8% | 0,59 | Disgust |

Kedua angka itu tidak bisa dibandingkan langsung karena data test-nya berbeda. Di data test RAF-DB yang sama, model FER2013 hanya mencapai 61,2% (macro-F1 0,49).

Keduanya dimulai dari bobot ImageNet dengan batch 16 dan 3 epoch untuk layer klasifikasi. Setelah itu semua layer dilatih 15 epoch untuk RAF-DB dan 6 epoch untuk FER2013. Untuk RAF-DB, augmentasi crop juga dibatasi (`scale=(0.8, 1.0)`) supaya bagian wajah tidak terpotong.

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

Tiap dataset punya notebook sendiri:

| Notebook | Isi | Model yang dihasilkan |
|---|---|---|
| [notebooks/rafdb.ipynb](notebooks/rafdb.ipynb) | Klasifikasi emosi dengan RAF-DB | `models/emotions_rafdb.pt` |
| [notebooks/fer2013.ipynb](notebooks/fer2013.ipynb) | Klasifikasi emosi dengan FER2013 | `models/emotions_fer2013.pt` |
| [notebooks/vggface2.ipynb](notebooks/vggface2.ipynb) | Pengenalan identitas wajah (opsional) | `models/faces.pt` |

Buka salah satunya di VS Code, pilih kernel Python yang sudah terpasang torch, atur sel setelan, lalu Run All.

| Setelan | Arti |
|---|---|
| `TRAIN` | `True` untuk training. `False` hanya menampilkan data dan menguji model yang sudah ada. |
| `BATCH_SIZE` | Kecilkan kalau muncul error CUDA out of memory. |
| `EPOCHS` | Jumlah epoch: (layer klasifikasi, semua layer). |

Training menimpa file model lama dengan nama yang sama.

### Tahap VGGFace2 (opsional)

Melatih model mengenali identitas wajah sebelum belajar emosi. Tahap ini belum pernah dijalankan penuh di project ini, dan angka di bagian Hasil tidak memakainya.

1. Setujui syarat non-komersial di [ProgramComputer/VGGFace2](https://huggingface.co/datasets/ProgramComputer/VGGFace2).
2. Jalankan `hf auth login`.
3. Jalankan [notebooks/vggface2.ipynb](notebooks/vggface2.ipynb). Unduhannya sekitar 1 GB.

Kalau `models/faces.pt` sudah ada, training emosi otomatis memakainya.

## Pemakaian

Model hasil training sudah disertakan di folder `models/`, jadi bisa langsung dipakai tanpa training ulang. Pasang library dulu di bagian [Instalasi](#instalasi). Model emosi dilatih dengan RAF-DB atau FER2013, jadi pakai hanya untuk keperluan non-komersial.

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
├── notebooks/rafdb.ipynb          training dan evaluasi RAF-DB
├── notebooks/fer2013.ipynb        training dan evaluasi FER2013
├── notebooks/vggface2.ipynb       tahap opsional pengenalan wajah
├── src/predict.py                 prediksi dari foto atau webcam
├── data/raw/                      unduhan asli
├── data/processed/                gambar siap training (dibuat notebook)
├── models/                        model hasil training
├── outputs/                       foto hasil prediksi
└── requirements.txt
```

Folder `data/` dan `outputs/` tidak masuk git. Model emosi di `models/` ikut disertakan, kecuali `faces.pt` (hasil tahap VGGFace2 yang opsional).

## Acuan

| Tahap | Notebook EmotiEffLib | Dataset di project ini |
|---|---|---|
| Identitas wajah (opsional) | `train_faces_torch.ipynb` | VGGFace2 |
| Emosi | `affectnet/train_emotions-pytorch.ipynb` | RAF-DB atau FER2013, pengganti AffectNet |

Perbedaan dengan acuan:

- Optimizer Adam biasa, bukan `RobustOptimizer` (SAM). Lebih cepat, akurasinya sedikit di bawah.
- Foto VGGFace2 hanya di-resize tanpa detektor MTCNN, karena sudah berupa potongan wajah.
- Checkpoint berisi `{arch, classes, state_dict, grayscale}`, bukan objek model utuh.

AffectNet butuh izin resmi, jadi tidak dipakai di project ini.
