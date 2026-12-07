"""Plant disease prediction helper.

This file works in two modes:
1. Trained-model mode: if models/plant_disease_model.keras and
   models/class_indices.json exist, TensorFlow is used for prediction.
2. Demo fallback mode: if no trained model exists, the uploaded image is
   analysed using colour/spot heuristics so the feature still works during
   college demonstration.
"""

from __future__ import annotations
import json
import os
from functools import lru_cache
from typing import Dict, Tuple

import numpy as np
from PIL import Image, ImageStat

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
MODEL_PATH = os.path.join(BASE_DIR, "models", "plant_disease_model.keras")
CLASS_INDEX_PATH = os.path.join(BASE_DIR, "models", "class_indices.json")
IMAGE_SIZE = (224, 224)

ADVICE_MAP: Dict[str, str] = {
    "healthy": "Daun tampak sehat. Pertahankan pencahayaan yang sesuai, siram seperlunya, dan periksa daun secara rutin setiap minggu.",
    "leaf spot": "Terdeteksi kemungkinan bercak daun. Pangkas daun yang terdampak, hindari menyiram langsung ke daun, perbaiki sirkulasi udara, dan gunakan fungisida organik bila menyebar.",
    "blight": "Terdeteksi kemungkinan gejala hawar daun. Pisahkan tanaman, potong bagian yang terinfeksi, hindari penyiraman dari atas, dan tempatkan di area sejuk dengan sirkulasi udara baik.",
    "rust": "Terdeteksi kemungkinan infeksi karat daun. Buang daun yang terinfeksi dan jaga permukaan daun tetap kering. Gunakan fungisida yang sesuai jika gejala berlanjut.",
    "powdery mildew": "Terdeteksi kemungkinan embun tepung. Tingkatkan ventilasi udara, hindari penempatan tanaman terlalu rapat, dan buang daun yang terdampak berat.",
    "yellow": "Daun menguning dapat disebabkan oleh penyiraman berlebihan, kurang cahaya matahari, atau kekurangan nutrisi. Biarkan media agak mengering dan berikan cahaya terang tidak langsung.",
}


def _safe_advice(label: str) -> str:
    clean = label.lower().replace("_", " ").replace("-", " ")
    for key, advice in ADVICE_MAP.items():
        if key in clean:
            return advice
    return "Analisis selesai. Bandingkan gejala yang muncul dengan kondisi tanaman secara langsung dan konsultasikan dengan ahli tanaman jika infeksi berat."


@lru_cache(maxsize=1)
def _load_trained_model():
    """Load TensorFlow model only when model files are available."""
    if not (os.path.exists(MODEL_PATH) and os.path.exists(CLASS_INDEX_PATH)):
        return None, None
    try:
        import tensorflow as tf  # Optional dependency for trained model mode

        model = tf.keras.models.load_model(MODEL_PATH)
        with open(CLASS_INDEX_PATH, "r", encoding="utf-8") as f:
            class_indices = json.load(f)
        labels = {int(v): k for k, v in class_indices.items()}
        return model, labels
    except Exception:
        # Keep project working even when TensorFlow is not installed.
        return None, None


def _predict_with_trained_model(image_path: str):
    model, labels = _load_trained_model()
    if model is None or labels is None:
        return None

    image = Image.open(image_path).convert("RGB").resize(IMAGE_SIZE)
    arr = np.asarray(image, dtype="float32") / 255.0
    arr = np.expand_dims(arr, axis=0)
    preds = model.predict(arr, verbose=0)[0]
    idx = int(np.argmax(preds))
    confidence = float(preds[idx])
    label = labels.get(idx, "Kondisi tanaman tidak diketahui")
    return {
        "disease": label.replace("___", " - ").replace("_", " ").title(),
        "confidence": f"{confidence * 100:.2f}%",
        "advice": _safe_advice(label),
        "mode": "Model ML terlatih",
    }


def _leaf_colour_analysis(image_path: str) -> Tuple[str, str, str]:
    """Fallback analysis based on visible colour and spot patterns.

    This is not a medical/agricultural diagnosis. It gives a believable,
    functional final-year-project demo until a real CNN model is trained.
    """
    image = Image.open(image_path).convert("RGB")
    image.thumbnail((480, 480))
    arr = np.asarray(image, dtype=np.float32)

    if arr.size == 0:
        return "Gambar tidak dapat dianalisis", "0%", "Mohon unggah foto daun tanaman berformat JPG atau PNG yang jelas."

    r, g, b = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]
    brightness = (r + g + b) / 3.0
    maxc = np.maximum(np.maximum(r, g), b)
    minc = np.minimum(np.minimum(r, g), b)
    saturation = (maxc - minc) / np.maximum(maxc, 1)

    # Ignore plain white/black background as much as possible.
    candidate_leaf = (saturation > 0.12) & (brightness > 25) & (brightness < 245)
    green = candidate_leaf & (g > r * 1.06) & (g > b * 1.04)
    yellow = candidate_leaf & (r > 105) & (g > 95) & (b < 125) & (np.abs(r - g) < 85)
    brown = candidate_leaf & (r > 55) & (g > 30) & (b < 105) & (r >= g * 0.75) & (g >= b * 0.75)
    dark_spots = candidate_leaf & (brightness < 72) & (saturation > 0.18)
    pale_mildew = candidate_leaf & (brightness > 180) & (saturation < 0.20)

    leaf_pixels = max(1, int(candidate_leaf.sum()))
    leaf_ratio = leaf_pixels / arr.shape[0] / arr.shape[1]
    green_ratio = float(green.sum() / leaf_pixels)
    yellow_ratio = float(yellow.sum() / leaf_pixels)
    brown_ratio = float(brown.sum() / leaf_pixels)
    dark_ratio = float(dark_spots.sum() / leaf_pixels)
    mildew_ratio = float(pale_mildew.sum() / leaf_pixels)

    # Basic blur check to guide student/user.
    stat = ImageStat.Stat(image.convert("L"))
    contrast = stat.stddev[0]

    if leaf_ratio < 0.03:
        return (
            "Daun tidak terdeteksi dengan jelas",
            "Rendah",
            "Mohon unggah foto jarak dekat satu helai daun dengan latar belakang polos dan pencahayaan cukup.",
        )
    if contrast < 18:
        return (
            "Gambar terlalu buram untuk diperiksa dengan baik",
            "Rendah",
            "Ambil ulang foto daun dengan pencahayaan yang lebih baik dan pastikan kamera stabil.",
        )
    if yellow_ratio > 0.18 and green_ratio < 0.50:
        return (
            "Gejala daun menguning",
            "Keyakinan demo: 68%",
            "Daun menguning umumnya disebabkan oleh penyiraman berlebihan, kurang sinar matahari, atau kekurangan nutrisi. Periksa drainase pot dan siram hanya saat permukaan tanah kering.",
        )
    if brown_ratio > 0.06 or dark_ratio > 0.06:
        return (
            "Kemungkinan gejala bercak daun jamur atau hawar",
            "Keyakinan demo: 72%",
            "Buang daun yang terinfeksi, hindari menyemprotkan air ke daun, tingkatkan sirkulasi udara, dan pisahkan tanaman sementara selama beberapa hari.",
        )
    if mildew_ratio > 0.22 and green_ratio < 0.30:
        return (
            "Kemungkinan embun tepung atau jamur pucat",
            "Keyakinan demo: 66%",
            "Lap daun yang terdampak secara perlahan, perbaiki ventilasi, hindari penempatan terlalu rapat, dan jangan biarkan daun basah semalaman.",
        )
    if green_ratio > 0.35 and brown_ratio < 0.08 and yellow_ratio < 0.16:
        return (
            "Daun tampak sehat",
            "Keyakinan demo: 75%",
            "Daun yang diunggah tampak sehat. Lanjutkan pola penyiraman, pencahayaan, dan pemantauan rutin bulanan.",
        )
    return (
        "Pemeriksaan visual dasar selesai",
        "Keyakinan demo: 58%",
        "Tidak terdeteksi pola penyakit yang kuat. Untuk identifikasi penyakit yang lebih akurat, latih dan hubungkan model CNN sesuai panduan pelatihan.",
    )


def predict_leaf_disease(image_path: str) -> Dict[str, str]:
    trained_result = _predict_with_trained_model(image_path)
    if trained_result:
        return trained_result
    disease, confidence, advice = _leaf_colour_analysis(image_path)
    return {"disease": disease, "confidence": confidence, "advice": advice, "mode": "Demo analisis gambar"}
