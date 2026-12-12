# Face → Emotion training (port PyTorch dari EmotiEffLib)

Semua kode ada di satu notebook: [face_emotion.ipynb](face_emotion.ipynb).

| Tahap | Notebook acuan | Dataset | Hasil |
|---|---|---|---|
| 1. `faces` (opsional) | `train_faces_torch.ipynb` | VGGFace2 (identitas) | backbone fitur wajah |
| 2. `emotions` | `affectnet/train_emotions-pytorch.ipynb` | FER2013 (pengganti AffectNet) | model emosi |

## Data (tidak ada di repo)
- **FER2013** (dipakai sekarang): unduh `fer2013.csv.zip` dari
  [chitradrishti/fer2013](https://huggingface.co/datasets/chitradrishti/fer2013) (MIT), unzip ke `data/raw/fer2013.csv`.
  Notebook mengubahnya ke `data/fer2013/{train,val,test}/<emosi>/` (28.709 / 3.589 / 3.589 gambar, 7 kelas).
- **VGGFace2** (opsional, tahap 1): mirror [ProgramComputer/VGGFace2](https://huggingface.co/datasets/ProgramComputer/VGGFace2)
  bersifat *gated* (non-komersial). Setujui syaratnya di halaman itu dengan akun HF Anda, lalu `hf auth login`.
  Notebook men-stream arsip 38 GB dan berhenti setelah 200 identitas × 60 foto (~1 GB terunduh), set `RUN_FACES = True`.
- **AffectNet**: perlu izin Mahoor Lab; fungsi `prepare_affectnet` sudah ada di notebook.

## Jalankan
```bash
pip install -r requirements.txt
jupyter notebook face_emotion.ipynb
```
Notebook aman di-*Run All*: training hanya jalan jika `TRAIN = True` di sel konfigurasi. Device otomatis CUDA → MPS → CPU.
Tahap 1 hanya jalan jika `RUN_FACES = True`; tanpa itu tahap 2 memakai bobot ImageNet.

## Beda dengan notebook acuan
- Adam biasa, bukan `RobustOptimizer` (SAM) — lebih cepat, sedikit di bawah akurasi notebook.
- Foto VGGFace2 hanya di-resize (sudah crop wajah), tanpa detektor MTCNN.
- Checkpoint emosi = `{arch, classes, state_dict}` di `runs/emotions.pt`, bukan pickle model utuh.
