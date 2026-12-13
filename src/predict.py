"""Tebak emosi dari foto atau webcam memakai model hasil training.
Default: models/emotions_rafdb.pt, atau models/emotions_fer2013.pt jika belum ada.

    python src/predict.py foto.jpg     # hasil disimpan ke outputs/hasil_foto.jpg
    python src/predict.py --webcam     # tekan q atau Esc untuk keluar
"""
import argparse
import sys
import warnings
from pathlib import Path
from typing import NamedTuple

import cv2
import numpy as np
import timm
import torch
from PIL import Image, ImageDraw, ImageOps
from torchvision import transforms

ROOT = Path(__file__).resolve().parent.parent   # akar project
TO_TENSOR = transforms.Compose([transforms.ToTensor(),
                                transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
FACE_DETECTOR = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
WINDOW = "emosi (q = keluar)"


class Bundle(NamedTuple):
    model: torch.nn.Module
    classes: list
    device: str
    grayscale: bool   # True untuk model FER2013


def default_model(models=ROOT / "models"):
    rafdb = models / "emotions_rafdb.pt"
    return rafdb if rafdb.exists() else models / "emotions_fer2013.pt"


def load_model(path=None):
    path = path or default_model()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    ck = torch.load(path, map_location="cpu")
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Mapping deprecated model name")
        model = timm.create_model(ck["arch"], pretrained=False, num_classes=len(ck["classes"]))
    model.load_state_dict(ck["state_dict"])
    return Bundle(model.to(device).eval(), ck["classes"], device, ck.get("grayscale", True))


def detect_faces(image):
    """Kotak (x, y, w, h) untuk tiap wajah frontal pada gambar PIL."""
    gray = np.asarray(image.convert("L"))
    min_side = max(48, min(gray.shape) // 20)
    boxes = FACE_DETECTOR.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(min_side, min_side))
    return [tuple(int(v) for v in box) for box in boxes]


def preprocess(face, grayscale):
    """Samakan dengan data training.
    FER2013: grayscale 48x48 diperbesar ke 224x224. RAF-DB: berwarna 100x100 diperbesar ke 224x224."""
    if grayscale:
        small = face.convert("L").resize((48, 48), Image.LANCZOS)
        return TO_TENSOR(small.resize((224, 224), Image.LANCZOS).convert("RGB"))
    small = face.convert("RGB").resize((100, 100), Image.LANCZOS)
    return TO_TENSOR(small.resize((224, 224), Image.BILINEAR))


def classify(bundle, faces, batch_size=32):
    """Daftar potongan wajah -> daftar {emosi: probabilitas}."""
    results = []
    with torch.no_grad():
        for i in range(0, len(faces), batch_size):
            batch = torch.stack([preprocess(f, bundle.grayscale) for f in faces[i:i + batch_size]]).to(bundle.device)
            for probs in bundle.model(batch).softmax(1).cpu().tolist():
                results.append(dict(zip(bundle.classes, probs)))
    return results


def analyze(bundle, image):
    """-> ([(kotak, probabilitas), ...], wajah_terdeteksi). Tanpa wajah, seluruh gambar yang dinilai."""
    boxes = detect_faces(image)
    found = bool(boxes)
    boxes = boxes or [(0, 0, image.width, image.height)]
    crops = [image.crop((x, y, x + w, y + h)) for x, y, w, h in boxes]
    return list(zip(boxes, classify(bundle, crops))), found


def annotate(image, faces):
    out = image.copy()
    draw = ImageDraw.Draw(out)
    size = max(14, min(out.size) // 25)
    for (x, y, w, h), probs in faces:
        name = max(probs, key=probs.get)
        label = f"{name} {probs[name]:.0%}"
        draw.rectangle((x, y, x + w - 1, y + h - 1), outline=(0, 255, 0), width=max(2, size // 6))
        top = max(0, y - size - 6)
        draw.rectangle((x, top, x + draw.textlength(label, font_size=size) + 8, top + size + 6), fill=(0, 255, 0))
        draw.text((x + 4, top + 1), label, fill=(0, 0, 0), font_size=size)
    return out


def run_photo(bundle, path, out_dir, show):
    image = ImageOps.exif_transpose(Image.open(path)).convert("RGB")   # foto HP sering tersimpan miring
    faces, found = analyze(bundle, image)
    if not found:
        print("Wajah tidak terdeteksi, seluruh gambar dianggap wajah.")
    for n, (_, probs) in enumerate(faces, 1):
        top3 = sorted(probs.items(), key=lambda kv: kv[1], reverse=True)[:3]
        print(f"Wajah {n}: " + ", ".join(f"{name} {p:.1%}" for name, p in top3))
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"hasil_{path.stem}.jpg"
    result = annotate(image, faces)
    result.save(out, quality=95)
    print("disimpan:", out)
    if show:
        result.show()


def run_webcam(bundle, index):
    camera = cv2.VideoCapture(index, cv2.CAP_DSHOW if sys.platform == "win32" else cv2.CAP_ANY)
    try:
        if not camera.isOpened():
            raise OSError(f"webcam {index} tidak bisa dibuka (sedang dipakai aplikasi lain?)")
        while True:
            ok, frame = camera.read()
            if not ok:
                raise OSError("gagal membaca gambar dari webcam")
            image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            faces, found = analyze(bundle, image)
            if found:
                frame = cv2.cvtColor(np.asarray(annotate(image, faces)), cv2.COLOR_RGB2BGR)
            cv2.imshow(WINDOW, frame)
            if cv2.waitKey(1) & 0xFF in (ord("q"), 27) or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                break
    finally:
        camera.release()
        cv2.destroyAllWindows()


def main(argv=None):
    parser = argparse.ArgumentParser(description="Tebak emosi dari foto atau webcam.")
    parser.add_argument("foto", nargs="*", type=Path, help="satu atau beberapa file gambar")
    parser.add_argument("--webcam", action="store_true", help="pakai webcam (default jika tanpa foto)")
    parser.add_argument("--camera", type=int, default=0, help="nomor webcam (default 0)")
    parser.add_argument("--model", type=Path, default=default_model(), help="file model (.pt)")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "outputs")
    parser.add_argument("--no-show", action="store_true", help="jangan buka jendela hasil foto")
    args = parser.parse_args(argv)

    if not args.model.exists():
        print(f"model tidak ada: {args.model}. Jalankan notebook dengan TRAIN = True dulu.", file=sys.stderr)
        return 1
    bundle = load_model(args.model)
    print("model:", args.model.name)
    try:
        if args.webcam or not args.foto:
            run_webcam(bundle, args.camera)
        else:
            for path in args.foto:
                run_photo(bundle, path, args.out_dir, not args.no_show)
    except OSError as e:
        print("error:", e, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
