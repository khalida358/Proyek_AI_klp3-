"""Modul rekomendasi tanaman berbasis kondisi lingkungan menggunakan ANN & CNN.

Memanfaatkan model terlatih yang sudah tersedia di folder ai_models:
- ANN: ai_models/integration_v1/ANN/ (plant_recommendation_ann.keras,
  plant_preprocessor.joblib, plant_label_encoder.joblib, ann_features.json)
- Metadata: ai_models/integration_v1/Dataset/plant_metadata.csv
- CNN (opsional klasifikasi foto ruangan): ai_models/integration_v1/CNN/
"""

from __future__ import annotations

import json
import os
import re
from functools import lru_cache
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
from PIL import Image

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
INTEGRATION_DIR = os.path.join(BASE_DIR, "ai_models", "integration_v1")
ANN_DIR = os.path.join(INTEGRATION_DIR, "ANN")
CNN_DIR = os.path.join(INTEGRATION_DIR, "CNN")
METADATA_PATH = os.path.join(INTEGRATION_DIR, "Dataset", "plant_metadata.csv")

# Pemetaan profil botani untuk 18 tanaman awal DB yang namanya berbeda dari plant_metadata.csv
LEGACY_PLANT_PROFILES: Dict[str, Dict[str, Any]] = {
    "money plant": {"plant_light": "brightIndirect", "plant_humidity": "medium", "plant_temp_min": 18, "plant_temp_max": 27},
    "snake plant": {"plant_light": "lowIndirect", "plant_humidity": "low", "plant_temp_min": 15, "plant_temp_max": 29},
    "peace lily": {"plant_light": "lowIndirect", "plant_humidity": "medium", "plant_temp_min": 18, "plant_temp_max": 27},
    "tulsi holy basil": {"plant_light": "strongDirect", "plant_humidity": "medium", "plant_temp_min": 18, "plant_temp_max": 35},
    "spider plant": {"plant_light": "brightIndirect", "plant_humidity": "medium", "plant_temp_min": 13, "plant_temp_max": 27},
    "monstera deliciosa": {"plant_light": "brightIndirect", "plant_humidity": "medium", "plant_temp_min": 18, "plant_temp_max": 30},
    "bougainvillea": {"plant_light": "strongDirect", "plant_humidity": "low", "plant_temp_min": 15, "plant_temp_max": 38},
    "hibiscus": {"plant_light": "strongDirect", "plant_humidity": "medium", "plant_temp_min": 18, "plant_temp_max": 32},
    "rose plant": {"plant_light": "strongDirect", "plant_humidity": "medium", "plant_temp_min": 15, "plant_temp_max": 30},
    "marigold": {"plant_light": "strongDirect", "plant_humidity": "medium", "plant_temp_min": 15, "plant_temp_max": 35},
    "curry leaf plant": {"plant_light": "strongDirect", "plant_humidity": "medium", "plant_temp_min": 18, "plant_temp_max": 35},
    "mint plant": {"plant_light": "mediumIndirect", "plant_humidity": "high", "plant_temp_min": 15, "plant_temp_max": 28},
    "lavender": {"plant_light": "strongDirect", "plant_humidity": "low", "plant_temp_min": 10, "plant_temp_max": 30},
    "cactus mix": {"plant_light": "strongDirect", "plant_humidity": "low", "plant_temp_min": 10, "plant_temp_max": 38},
    "calathea": {"plant_light": "mediumIndirect", "plant_humidity": "high", "plant_temp_min": 18, "plant_temp_max": 27},
    "fern": {"plant_light": "mediumIndirect", "plant_humidity": "high", "plant_temp_min": 15, "plant_temp_max": 26},
    "orchid": {"plant_light": "brightIndirect", "plant_humidity": "high", "plant_temp_min": 18, "plant_temp_max": 28},
    "bonsai ficus": {"plant_light": "brightIndirect", "plant_humidity": "medium", "plant_temp_min": 15, "plant_temp_max": 28},
}

PLANT_LIGHT_LABELS = {
    "lowIndirect": "Cahaya redup tidak langsung",
    "mediumIndirect": "Cahaya sedang tidak langsung",
    "brightIndirect": "Cahaya terang tidak langsung",
    "strongDirect": "Sinar matahari langsung",
}

PLANT_HUMIDITY_LABELS = {
    "low": "Kelembapan rendah (kering)",
    "medium": "Kelembapan sedang",
    "high": "Kelembapan tinggi",
    "veryHigh": "Kelembapan sangat tinggi",
}

ROOM_CLASS_LABELS_ID = {
    "Bathroom": "Kamar Mandi",
    "Bedroom": "Kamar Tidur",
    "Dining Room": "Ruang Makan",
    "Kitchen": "Dapur",
    "Living Room": "Ruang Tamu",
}

SPECIFIC_LOCATION_LABELS = {
    "dapur": "Dapur (Dalam Rumah)",
    "ruang_tamu": "Ruang Tamu (Dalam Rumah)",
    "kamar_tidur": "Kamar Tidur (Dalam Rumah)",
    "kamar_mandi": "Kamar Mandi (Dalam Rumah)",
    "ruangan_dalam_lainnya": "Dalam Rumah",
    "dalam_rumah": "Dalam Rumah",
    "teras": "Teras Rumah (Luar Ruangan)",
    "balkon": "Balkon (Luar Ruangan)",
    "halaman_depan": "Halaman Depan (Luar Ruangan)",
    "halaman_belakang": "Halaman Belakang (Luar Ruangan)",
    "halaman": "Halaman Rumah (Luar Ruangan)",
    "luar_rumah_lainnya": "Area Luar Rumah",
}

INDOOR_LOCATIONS = {"dapur", "ruang_tamu", "kamar_tidur", "kamar_mandi", "ruangan_dalam_lainnya", "dalam_rumah"}
OUTDOOR_LOCATIONS = {"teras", "balkon", "halaman_depan", "halaman_belakang", "halaman", "luar_rumah_lainnya"}


@lru_cache(maxsize=1)
def _load_ann_bundle():
    preprocessor = joblib.load(os.path.join(ANN_DIR, "plant_preprocessor.joblib"))
    label_encoder = joblib.load(os.path.join(ANN_DIR, "plant_label_encoder.joblib"))
    with open(os.path.join(ANN_DIR, "ann_features.json"), "r", encoding="utf-8") as f:
        feature_order = json.load(f)
    import keras
    model = keras.models.load_model(os.path.join(ANN_DIR, "plant_recommendation_ann.keras"))
    return model, preprocessor, label_encoder, feature_order


@lru_cache(maxsize=1)
def _load_metadata_map() -> Dict[str, Dict[str, Any]]:
    df = pd.read_csv(METADATA_PATH)
    meta_map: Dict[str, Dict[str, Any]] = {}
    for _, row in df.iterrows():
        key = str(row["plant_name"]).strip().lower()
        meta_map[key] = {
            "plant_light": str(row["plant_light"]).strip(),
            "plant_humidity": str(row["plant_humidity"]).strip(),
            "plant_temp_min": float(row["plant_temp_min"]),
            "plant_temp_max": float(row["plant_temp_max"]),
        }
    return meta_map


@lru_cache(maxsize=1)
def _load_cnn_bundle():
    import keras
    extractor = keras.models.load_model(os.path.join(CNN_DIR, "mobilenetv2_feature_extractor.keras"))
    classifier = keras.models.load_model(os.path.join(CNN_DIR, "room_classifier_final.keras"))
    with open(os.path.join(CNN_DIR, "room_classes.json"), "r", encoding="utf-8") as f:
        room_classes = json.load(f)
    return extractor, classifier, room_classes


def classify_room_image(image_path: str) -> Dict[str, Any]:
    """Klasifikasikan foto ruangan menggunakan MobileNetV2 + room_classifier_final.keras."""
    import keras
    extractor, classifier, room_classes = _load_cnn_bundle()
    img = Image.open(image_path).convert("RGB").resize((160, 160))
    arr = np.asarray(img, dtype="float32")
    arr = keras.applications.mobilenet_v2.preprocess_input(arr)
    arr = np.expand_dims(arr, axis=0)
    features = extractor.predict(arr, verbose=0)
    probs = classifier.predict(features, verbose=0)[0]
    idx = int(np.argmax(probs))
    raw_label = room_classes[idx] if idx < len(room_classes) else "Living Room"
    return {
        "room_class": raw_label,
        "room_label_id": ROOM_CLASS_LABELS_ID.get(raw_label, raw_label),
        "confidence": round(float(probs[idx]) * 100, 1),
    }


def _classify_temp_category(temp_min: float, temp_max: float) -> str:
    avg = (temp_min + temp_max) / 2.0
    if avg < 22.0:
        return "Sejuk"
    if avg <= 28.0:
        return "Normal"
    return "Panas"


def _classify_humidity_category(pct: float) -> str:
    if pct < 45.0:
        return "Kering"
    if pct <= 68.0:
        return "Sedang"
    return "Lembap"


def _infer_profile_from_plant_dict(plant: Dict[str, Any]) -> Dict[str, Any]:
    """Ambil profil fitur ANN dari metadata CSV, pemetaan legacy, atau deskripsi DB."""
    name_key = str(plant.get("name", "")).strip().lower()
    meta_map = _load_metadata_map()
    if name_key in meta_map:
        return meta_map[name_key]
    if name_key in LEGACY_PLANT_PROFILES:
        return LEGACY_PLANT_PROFILES[name_key]

    sun_text = str(plant.get("sunlight", "")).lower()
    if "langsung" in sun_text or "full sun" in sun_text:
        p_light = "strongDirect"
    elif "redup" in sun_text or "low" in sun_text or "shade" in sun_text:
        p_light = "lowIndirect"
    elif "sedang" in sun_text or "medium" in sun_text:
        p_light = "mediumIndirect"
    else:
        p_light = "brightIndirect"

    cat_text = str(plant.get("category", "")).lower()
    if "cactus" in cat_text or "succulent" in cat_text:
        p_hum = "low"
    elif "fern" in cat_text or "prayer" in cat_text:
        p_hum = "high"
    else:
        p_hum = "medium"

    return {
        "plant_light": p_light,
        "plant_humidity": p_hum,
        "plant_temp_min": 18.0,
        "plant_temp_max": 28.0,
    }


def parse_environment_description(
    description: str,
    location: str = "",
    overrides: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Ekstrak lokasi, cahaya, suhu, dan kelembapan dari teks Bahasa Indonesia tanpa menebak.

    Jika salah satu komponen penting belum disebutkan dan tidak diberikan melalui kolom pelengkap,
    bagian tersebut dimasukkan ke `missing_fields` agar pengguna melengkapinya.
    """
    overrides = overrides or {}
    raw_text = (description or "").strip()
    lower = raw_text.lower()

    # 1. Lokasi: dalam_rumah | halaman
    loc_val = (location or "").strip().lower()
    if loc_val not in ("dalam_rumah", "halaman"):
        if any(k in lower for k in ("halaman", "luar rumah", "luar ruangan", "outdoor", "teras", "balkon", "pekarangan", "taman", "kebun")):
            loc_val = "halaman"
        elif any(k in lower for k in ("dalam rumah", "dalam ruangan", "indoor", "ruang tamu", "kamar", "dapur", "ruang kerja", "meja kerja", "ruangan")):
            loc_val = "dalam_rumah"
        else:
            loc_val = ""

    # 2. Cahaya -> Rendah | Sedang | Tinggi
    room_light: Optional[str] = None
    light_detail: Optional[str] = None

    override_light = str(overrides.get("room_light") or "").strip()
    if override_light in ("Rendah", "Sedang", "Tinggi"):
        room_light = override_light
        light_detail = f"Dipilih langsung ({override_light})"
    else:
        # Cek durasi sinar matahari langsung (contoh: "5 jam", "selama 6 jam")
        sun_hours_match = re.search(r"(\d+(?:[.,]\d+)?)\s*jam", lower)
        has_negated_direct = any(k in lower for k in ("tidak terkena sinar matahari langsung", "tanpa sinar matahari langsung", "tidak kena matahari langsung", "bukan matahari langsung"))
        has_direct_word = (not has_negated_direct) and any(k in lower for k in ("matahari langsung", "sinar langsung", "terik", "full sun", "panas matahari", "tanpa atap"))
        has_low_word = any(k in lower for k in ("redup", "teduh", "gelap", "minim cahaya", "kurang cahaya", "cahaya rendah", "tidak kena matahari", "tidak ada matahari", "low light"))
        has_medium_word = has_negated_direct or any(k in lower for k in ("tidak langsung", "sedang", "cukup terang", "cukup cahaya", "dekat jendela", "tersaring", "semi teduh", "cahaya pagi", "matahari pagi", "terang"))

        if has_low_word:
            room_light = "Rendah"
            light_detail = "Cahaya redup / teduh"
        elif has_direct_word:
            if sun_hours_match:
                hrs = float(sun_hours_match.group(1).replace(",", "."))
                if hrs >= 4.0:
                    room_light = "Tinggi"
                    light_detail = f"Sinar matahari langsung ({hrs:g} jam/hari)"
                else:
                    room_light = "Sedang"
                    light_detail = f"Sinar matahari langsung terbatas ({hrs:g} jam/hari)"
            else:
                room_light = "Tinggi"
                light_detail = "Sinar matahari langsung"
        elif sun_hours_match and any(k in lower for k in ("matahari", "cahaya", "sinar", "terkena")):
            hrs = float(sun_hours_match.group(1).replace(",", "."))
            if hrs >= 4.0:
                room_light = "Tinggi"
                light_detail = f"Paparan cahaya {hrs:g} jam/hari"
            elif hrs >= 1.5:
                room_light = "Sedang"
                light_detail = f"Paparan cahaya {hrs:g} jam/hari"
            else:
                room_light = "Rendah"
                light_detail = f"Paparan cahaya minim ({hrs:g} jam/hari)"
        elif has_medium_word:
            room_light = "Sedang"
            light_detail = "Cahaya sedang / terang tidak langsung"

    # 3. Suhu -> room_temp_min, room_temp_max, room_temperature
    room_temp_min: Optional[float] = None
    room_temp_max: Optional[float] = None
    room_temperature: Optional[str] = None
    temp_detail: Optional[str] = None

    override_temp = str(overrides.get("room_temp") or "").strip().replace(",", ".")
    if override_temp:
        try:
            t_val = float(override_temp)
            if -10.0 <= t_val <= 55.0:
                room_temp_min = max(-10.0, t_val - 2.0)
                room_temp_max = min(50.0, t_val + 2.0)
                room_temperature = _classify_temp_category(room_temp_min, room_temp_max)
                temp_detail = f"{t_val:g}°C ({room_temperature})"
        except ValueError:
            pass

    if room_temperature is None:
        range_match = re.search(
            r"(\d+(?:[.,]\d+)?)\s*(?:-|sampai|hingga|s\.?d\.?)\s*(\d+(?:[.,]\d+)?)\s*(?:°\s*c|derajat\s*c(?:elsius)?|celcius|celsius|\bc\b)",
            lower,
        )
        single_match = re.search(
            r"(?:suhu(?:\s+sekitar|\s+rata-rata|\s+ruangan)?\s*(?:sekitar|kurang\s+lebih|±)?\s*)?(\d+(?:[.,]\d+)?)\s*(?:°\s*c|derajat\s*c(?:elsius)?|derajat|celcius|celsius)",
            lower,
        )
        if not single_match:
            single_match = re.search(r"suhu(?:\s+sekitar)?\s+(\d+(?:[.,]\d+)?)\b", lower)

        if range_match:
            t1 = float(range_match.group(1).replace(",", "."))
            t2 = float(range_match.group(2).replace(",", "."))
            t_low, t_high = min(t1, t2), max(t1, t2)
            if -10.0 <= t_low and t_high <= 55.0:
                room_temp_min, room_temp_max = t_low, t_high
                room_temperature = _classify_temp_category(room_temp_min, room_temp_max)
                temp_detail = f"{t_low:g}–{t_high:g}°C ({room_temperature})"
        elif single_match:
            t_val = float(single_match.group(1).replace(",", "."))
            if -10.0 <= t_val <= 55.0:
                room_temp_min = max(-10.0, t_val - 2.0)
                room_temp_max = min(50.0, t_val + 2.0)
                room_temperature = _classify_temp_category(room_temp_min, room_temp_max)
                temp_detail = f"{t_val:g}°C ({room_temperature})"
        else:
            # Kata deskriptif suhu eksplisit
            if any(k in lower for k in ("suhu panas", "udaranya panas", "sangat panas", "panas terik", "gerah")):
                room_temperature = "Panas"
                room_temp_min, room_temp_max = 28.0, 34.0
                temp_detail = "Panas (~28–34°C)"
            elif any(k in lower for k in ("suhu dingin", "suhu sejuk", "ber-ac", "ruangan ac", "dingin", "sejuk", "adem")):
                room_temperature = "Sejuk"
                room_temp_min, room_temp_max = 16.0, 22.0
                temp_detail = "Sejuk (~16–22°C)"
            elif any(k in lower for k in ("suhu normal", "suhu ruang", "hangat nyaman")):
                room_temperature = "Normal"
                room_temp_min, room_temp_max = 21.0, 27.0
                temp_detail = "Normal (~21–27°C)"

    # 4. Kelembapan -> Kering | Sedang | Lembap
    room_humidity: Optional[str] = None
    humidity_pct: Optional[float] = None
    humidity_detail: Optional[str] = None

    override_hum_pct = str(overrides.get("room_humidity_pct") or "").strip().replace(",", ".")
    override_hum_cat = str(overrides.get("room_humidity") or "").strip()
    if override_hum_pct:
        try:
            h_val = float(override_hum_pct)
            if 0.0 <= h_val <= 100.0:
                humidity_pct = h_val
                room_humidity = _classify_humidity_category(h_val)
                humidity_detail = f"{h_val:g}% ({room_humidity})"
        except ValueError:
            pass
    elif override_hum_cat in ("Kering", "Sedang", "Lembap"):
        room_humidity = override_hum_cat
        humidity_detail = f"Dipilih langsung ({override_hum_cat})"

    if room_humidity is None:
        hum_range = re.search(
            r"(?:kelembap?an\s*(?:sekitar|udara)?\s*)?(\d+(?:[.,]\d+)?)\s*(?:-|sampai|hingga)\s*(\d+(?:[.,]\d+)?)\s*(?:%|persen)",
            lower,
        )
        hum_single = re.search(
            r"(?:kelembap?an\s*(?:sekitar|udara)?\s*)?(\d+(?:[.,]\d+)?)\s*(?:%|persen)",
            lower,
        )
        if not hum_single:
            hum_single = re.search(r"kelembap?an(?:\s+sekitar)?\s+(\d+(?:[.,]\d+)?)\b", lower)

        if hum_range:
            h1 = float(hum_range.group(1).replace(",", "."))
            h2 = float(hum_range.group(2).replace(",", "."))
            avg_h = (h1 + h2) / 2.0
            if 0.0 <= avg_h <= 100.0:
                humidity_pct = avg_h
                room_humidity = _classify_humidity_category(avg_h)
                humidity_detail = f"{min(h1, h2):g}–{max(h1, h2):g}% ({room_humidity})"
        elif hum_single:
            h_val = float(hum_single.group(1).replace(",", "."))
            if 0.0 <= h_val <= 100.0:
                humidity_pct = h_val
                room_humidity = _classify_humidity_category(h_val)
                humidity_detail = f"{h_val:g}% ({room_humidity})"
        else:
            if any(k in lower for k in ("kelembapan rendah", "kelembaban rendah", "udara kering", "sangat kering", "kering")):
                room_humidity = "Kering"
                humidity_detail = "Kering"
            elif any(k in lower for k in ("kelembapan tinggi", "kelembaban tinggi", "sangat lembap", "sangat lembab", "lembap", "lembab")):
                room_humidity = "Lembap"
                humidity_detail = "Lembap"
            elif any(k in lower for k in ("kelembapan sedang", "kelembaban sedang", "kelembapan normal", "kelembaban normal")):
                room_humidity = "Sedang"
                humidity_detail = "Sedang"

    missing_fields: List[str] = []
    if not loc_val:
        missing_fields.append("lokasi")
    if room_light is None:
        missing_fields.append("cahaya")
    if room_temperature is None or room_temp_min is None or room_temp_max is None:
        missing_fields.append("suhu")
    if room_humidity is None:
        missing_fields.append("kelembapan")

    return {
        "complete": len(missing_fields) == 0,
        "missing_fields": missing_fields,
        "location": loc_val,
        "location_label": "Halaman / Luar Ruangan" if loc_val == "halaman" else ("Dalam Rumah" if loc_val == "dalam_rumah" else ""),
        "room_light": room_light,
        "light_detail": light_detail,
        "room_temperature": room_temperature,
        "room_temp_min": room_temp_min,
        "room_temp_max": room_temp_max,
        "temp_detail": temp_detail,
        "room_humidity": room_humidity,
        "humidity_pct": humidity_pct,
        "humidity_detail": humidity_detail,
    }


def _build_match_reason(
    plant: Dict[str, Any],
    profile: Dict[str, Any],
    env: Dict[str, Any],
    ann_label: str,
) -> str:
    p_light = PLANT_LIGHT_LABELS.get(profile["plant_light"], profile["plant_light"])
    p_hum = PLANT_HUMIDITY_LABELS.get(profile["plant_humidity"], profile["plant_humidity"])
    t_min = int(round(profile["plant_temp_min"]))
    t_max = int(round(profile["plant_temp_max"]))
    loc_txt = "halaman terbuka" if env["location"] == "halaman" else "dalam rumah"
    return (
        f"Diprediksi {ann_label} untuk kondisi {loc_txt}: tanaman ini membutuhkan {p_light.lower()}, "
        f"{p_hum.lower()}, dan rentang suhu {t_min}–{t_max}°C."
    )


def recommend_plants_with_ann(
    plants: List[Dict[str, Any]],
    env: Dict[str, Any],
    top_k: int = 12,
) -> Dict[str, Any]:
    """Proses kondisi lingkungan + seluruh katalog tanaman menggunakan model ANN."""
    if not env.get("complete"):
        raise ValueError("Data kondisi lingkungan belum lengkap.")

    model, preprocessor, label_encoder, feature_order = _load_ann_bundle()
    classes = list(label_encoder.classes_)
    idx_cocok = classes.index("Cocok")
    idx_cukup = classes.index("Cukup cocok")

    rows = []
    profiles = []
    for p in plants:
        prof = _infer_profile_from_plant_dict(p)
        profiles.append(prof)
        rows.append({
            "room_light": env["room_light"],
            "room_humidity": env["room_humidity"],
            "room_temperature": env["room_temperature"],
            "plant_light": prof["plant_light"],
            "plant_humidity": prof["plant_humidity"],
            "room_temp_min": env["room_temp_min"],
            "room_temp_max": env["room_temp_max"],
            "plant_temp_min": prof["plant_temp_min"],
            "plant_temp_max": prof["plant_temp_max"],
        })

    df_input = pd.DataFrame(rows)[feature_order]
    X_transformed = preprocessor.transform(df_input)
    probs = model.predict(X_transformed, verbose=0)
    pred_indices = np.argmax(probs, axis=1)
    pred_labels = label_encoder.inverse_transform(pred_indices)

    location = env["location"]
    room_light = env["room_light"]
    t_avg = (env["room_temp_min"] + env["room_temp_max"]) / 2.0

    scored_results = []
    counts = {"Cocok": 0, "Cukup cocok": 0, "Tidak cocok": 0}

    for p, prof, prob_vec, raw_label in zip(plants, profiles, probs, pred_labels):
        label = str(raw_label)
        counts[label] = int(counts.get(label, 0)) + 1
        if label == "Tidak cocok":
            continue

        p_cocok = float(prob_vec[idx_cocok])
        p_cukup = float(prob_vec[idx_cukup])
        ann_score = p_cocok if label == "Cocok" else (0.5 + 0.45 * p_cukup)

        # Penyesuaian peringkat berdasarkan kesesuaian lokasi & toleransi suhu nyata (tanpa mengubah label ANN)
        rank_bonus = 0.0
        p_light = prof["plant_light"]
        cat_lower = str(p.get("category", "")).lower()

        if location == "halaman":
            if room_light == "Tinggi":
                if p_light == "strongDirect":
                    rank_bonus += 0.25
                elif p_light == "brightIndirect":
                    rank_bonus += 0.06
                elif p_light == "lowIndirect":
                    rank_bonus -= 0.18
            if cat_lower in ("outdoor", "cactus", "succulent", "palms", "flowering", "herb"):
                rank_bonus += 0.05
        else:  # dalam_rumah
            if p_light == "strongDirect":
                rank_bonus -= 0.22
            elif p_light in ("lowIndirect", "mediumIndirect", "brightIndirect"):
                rank_bonus += 0.08
            if cat_lower in ("indoor", "aroids", "prayer plants", "vines & trailing", "ferns"):
                rank_bonus += 0.05

        if prof["plant_temp_min"] <= t_avg <= prof["plant_temp_max"]:
            rank_bonus += 0.08
        else:
            rank_bonus -= 0.12

        if int(p.get("stock") or 0) > 0:
            rank_bonus += 0.01

        confidence_pct = round(float(max(p_cocok, p_cukup)) * 100, 1)
        scored_results.append((
            1 if label == "Cocok" else 0,
            ann_score + rank_bonus,
            {
                **p,
                "match_label": label,
                "match_percent": confidence_pct,
                "match_reason": _build_match_reason(p, prof, env, label),
                "plant_light_label": PLANT_LIGHT_LABELS.get(p_light, p_light),
                "plant_humidity_label": PLANT_HUMIDITY_LABELS.get(prof["plant_humidity"], prof["plant_humidity"]),
                "temp_range": f"{int(round(prof['plant_temp_min']))}–{int(round(prof['plant_temp_max']))}°C",
            },
        ))

    scored_results.sort(key=lambda item: (-item[0], -item[1], item[2]["name"]))
    top_plants = [item[2] for item in scored_results[:top_k]]

    return {
        "recommendations": top_plants,
        "summary_counts": counts,
        "total_evaluated": len(plants),
    }


def detect_specific_location(text: str) -> str:
    """Deteksi lokasi penempatan spesifik dalam Bahasa Indonesia maupun Inggris."""
    lower = (text or "").lower()
    # Cek lokasi spesifik terlebih dahulu sebelum yang umum
    if any(k in lower for k in ("kamar mandi", "toilet", "wc", "bathroom")):
        return "kamar_mandi"
    if any(k in lower for k in ("kamar tidur", "kamar", "bedroom")):
        return "kamar_tidur"
    if any(k in lower for k in ("dapur", "kitchen")):
        return "dapur"
    if any(k in lower for k in ("ruang tamu", "ruang keluarga", "living room")):
        return "ruang_tamu"
    if any(k in lower for k in ("ruang makan", "ruang kerja", "kantor", "meja kerja", "koridor", "lorong", "dalam rumah", "dalam ruangan", "indoor", "ruangan")):
        return "ruangan_dalam_lainnya"
    if any(k in lower for k in ("teras rumah", "teras", "beranda", "patio", "porch")):
        return "teras"
    if any(k in lower for k in ("balkon", "balcony")):
        return "balkon"
    if any(k in lower for k in ("halaman depan", "pekarangan depan", "depan rumah")):
        return "halaman_depan"
    if any(k in lower for k in ("halaman belakang", "pekarangan belakang", "belakang rumah")):
        return "halaman_belakang"
    if any(k in lower for k in ("halaman rumah", "halaman", "pekarangan", "taman", "kebun", "yard", "garden")):
        return "halaman"
    if any(k in lower for k in ("luar rumah", "luar ruangan", "outdoor", "rooftop", "atap terbuka")):
        return "luar_rumah_lainnya"
    return ""


def parse_chat_environment_state(message: str, prev_state: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Ekstrak dan gabungkan lokasi spesifik, kondisi lingkungan, serta preferensi dari percakapan.

    Aturan ketat:
    - Tidak pernah mengarang nilai cahaya, suhu, atau kelembapan yang tidak disebut pengguna.
    - Mempertahankan state dari pesan sebelumnya kecuali pengguna menimpanya secara eksplisit.
    """
    prev = dict(prev_state or {})
    text = (message or "").strip()
    lower = text.lower()

    # 1. Lokasi spesifik (timpa hanya jika pesan baru menyebut lokasi baru)
    new_loc = detect_specific_location(lower)
    location = new_loc or prev.get("location", "")

    # 2. Gunakan parser kondisi lingkungan untuk pesan saat ini saja (tanpa menebak)
    parsed = parse_environment_description(text, location=("dalam_rumah" if location in INDOOR_LOCATIONS else ("halaman" if location in OUTDOOR_LOCATIONS else "")))

    # Frasa khusus tambahan seperti "tidak terlalu terkena matahari" / "tidak terkena banyak matahari"
    if parsed["room_light"] is None and any(
        k in lower for k in ("tidak terlalu terkena matahari", "tidak terlalu kena matahari", "tidak banyak matahari", "teduh sebagian", "cahaya terbatas")
    ):
        parsed["room_light"] = "Sedang"
        parsed["light_detail"] = "Cahaya sedang / tidak terlalu terkena matahari langsung"

    room_light = parsed["room_light"] or prev.get("room_light")
    light_detail = parsed["light_detail"] or prev.get("light_detail")

    room_temperature = parsed["room_temperature"] or prev.get("room_temperature")
    room_temp_min = parsed["room_temp_min"] if parsed["room_temp_min"] is not None else prev.get("room_temp_min")
    room_temp_max = parsed["room_temp_max"] if parsed["room_temp_max"] is not None else prev.get("room_temp_max")
    temp_detail = parsed["temp_detail"] or prev.get("temp_detail")

    room_humidity = parsed["room_humidity"] or prev.get("room_humidity")
    humidity_pct = parsed["humidity_pct"] if parsed["humidity_pct"] is not None else prev.get("humidity_pct")
    humidity_detail = parsed["humidity_detail"] or prev.get("humidity_detail")

    # 3. Preferensi tambahan (akumulatif)
    prefs = dict(prev.get("preferences") or {})
    if any(k in lower for k in ("pohon", "tree", "ukuran besar", "tanaman besar", "tinggi besar")):
        prefs["wants_tree"] = True
    if any(k in lower for k in ("kecil", "mungil", "meja", "mini")):
        prefs["wants_compact"] = True
    if any(k in lower for k in ("tahan panas", "tahan suhu panas", "anti panas", "tahan terik")):
        prefs["heat_tolerant"] = True
    if any(k in lower for k in ("tidak perlu sering disiram", "jarang disiram", "jarang siram", "hemat air", "tidak sering disiram", "tahan kering", "tahan kekeringan", "low water")):
        prefs["low_water"] = True
    if any(k in lower for k in ("mudah dirawat", "mudah", "pemula", "minim perawatan", "low maintenance", "gampang")):
        prefs["easy_care"] = True
    if any(k in lower for k in ("berbunga", "bunga", "flower")):
        prefs["flowering"] = True
    if any(k in lower for k in ("herbal", "masak", "bumbu", "herb")):
        prefs["herb"] = True

    budget_match = re.search(
        r"(?:di bawah|bawah|kurang dari|maksimal|maks|under|below|budget|anggaran)\s*(?:rp\.?\s*)?(\d+(?:[.,]\d+)?)",
        re.sub(r"(\d)\.(\d{3})", r"\1\2", lower),
    )
    if budget_match:
        try:
            prefs["budget"] = int(float(budget_match.group(1).replace(",", ".")))
        except ValueError:
            pass

    missing_env: List[str] = []
    if not location:
        missing_env.append("lokasi")
    if room_light is None:
        missing_env.append("cahaya")
    if room_temperature is None or room_temp_min is None or room_temp_max is None:
        missing_env.append("suhu")
    if room_humidity is None:
        missing_env.append("kelembapan")

    return {
        "location": location,
        "location_label": SPECIFIC_LOCATION_LABELS.get(location, ""),
        "location_group": "dalam_rumah" if location in INDOOR_LOCATIONS else ("halaman" if location in OUTDOOR_LOCATIONS else ""),
        "room_light": room_light,
        "light_detail": light_detail,
        "room_temperature": room_temperature,
        "room_temp_min": room_temp_min,
        "room_temp_max": room_temp_max,
        "temp_detail": temp_detail,
        "room_humidity": room_humidity,
        "humidity_pct": humidity_pct,
        "humidity_detail": humidity_detail,
        "preferences": prefs,
        "missing_env": missing_env,
        "has_full_env": len(missing_env) == 0,
        "has_new_location_or_env": bool(
            new_loc
            or parsed["room_light"] is not None
            or parsed["room_temperature"] is not None
            or parsed["room_humidity"] is not None
            or any(
                k in lower
                for k in (
                    "pohon", "tahan panas", "tidak perlu sering disiram", "jarang disiram",
                    "mudah dirawat", "hemat air", "berbunga", "herbal",
                )
            )
        ),
    }


def _passes_specific_location(plant: Dict[str, Any], prof: Dict[str, Any], location: str, state: Dict[str, Any]) -> Tuple[bool, float]:
    """Saring tanaman berdasarkan kesesuaian lokasi spesifik memakai karakteristik botani nyata."""
    p_light = prof["plant_light"]
    p_hum = prof["plant_humidity"]
    p_tmin = prof["plant_temp_min"]
    p_tmax = prof["plant_temp_max"]
    size = str(plant.get("size", "")).lower()
    cat = str(plant.get("category", "")).lower()
    name_l = str(plant.get("name", "")).lower()
    desc_l = str(plant.get("description", "")).lower()
    sun_l = str(plant.get("sunlight", "")).lower()
    bonus = 0.0

    if not location:
        return True, 0.0

    if location == "kamar_mandi":
        # Kamar mandi lembap, cahaya tidak langsung; tolak tanaman gurun/kering atau matahari langsung terik
        if p_light == "strongDirect" or p_hum == "low":
            return False, 0.0
        if p_hum in ("high", "veryHigh"):
            bonus += 3.0
        if p_light in ("lowIndirect", "mediumIndirect"):
            bonus += 1.5
        if size in ("besar", "large"):
            return False, 0.0
        if cat in ("ferns", "prayer plants", "aroids") or any(w in name_l for w in ("fern", "peace lily", "pothos", "orchid", "bamboo")):
            bonus += 2.0

    elif location == "kamar_tidur":
        # Kamar tidur: cahaya rendah-sedang, tidak cocok matahari terik langsung atau tanaman luar besar/berduri
        if p_light == "strongDirect":
            return False, 0.0
        if "cactus" in cat or "cactus" in name_l or p_hum == "veryHigh":
            return False, 0.0
        if size in ("besar", "large"):
            bonus -= 1.0
        else:
            bonus += 1.5
        if p_light in ("lowIndirect", "mediumIndirect"):
            bonus += 2.0
        if any(w in name_l for w in ("snake", "peace lily", "zz", "aglaonema", "pothos", "lavender", "spider")):
            bonus += 2.5

    elif location == "dapur":
        # Dapur: ukuran kecil/sedang, cahaya sedang/terang tidak langsung, tahan hangat, bukan pohon besar
        if size in ("besar", "large") or any(w in name_l for w in ("tree", "palm", "bonsai")):
            return False, 0.0
        if p_light == "strongDirect" and state.get("room_light") != "Tinggi":
            return False, 0.0
        if size in ("kecil", "small", "sedang", "medium"):
            bonus += 1.5
        if cat in ("herb", "vines & trailing", "indoor", "succulent"):
            bonus += 2.0
        if any(w in name_l for w in ("mint", "basil", "curry", "pothos", "peperomia", "spider", "aloe")):
            bonus += 2.5

    elif location == "ruang_tamu":
        # Ruang tamu: fleksibel ukuran kecil s.d. besar selama toleran indoor (bukan matahari terik luar ruangan murni)
        if p_light == "strongDirect":
            return False, 0.0
        if p_hum == "veryHigh":
            bonus -= 1.5
        if p_light in ("lowIndirect", "mediumIndirect", "brightIndirect"):
            bonus += 2.0
        if cat in ("indoor", "aroids", "palms", "ficus & fig", "prayer plants", "premium"):
            bonus += 1.5

    elif location == "ruangan_dalam_lainnya":
        if p_light == "strongDirect":
            return False, 0.0
        bonus += 1.0

    elif location == "teras":
        # Teras: terang tidak langsung hingga matahari langsung sebagian; hindari tanaman yang butuh sangat lembap & gelap
        if p_hum == "veryHigh" and state.get("room_humidity") != "Lembap":
            return False, 0.0
        if p_light in ("brightIndirect", "strongDirect", "mediumIndirect"):
            bonus += 2.0
        elif p_light == "lowIndirect":
            bonus -= 2.0

    elif location == "balkon":
        # Balkon: pot kecil/sedang/merambat/berbunga/sukulen; tolak pohon halaman berukuran sangat besar
        if p_light == "lowIndirect" and state.get("room_light") == "Tinggi":
            return False, 0.0
        if size in ("besar", "large") and "tree" in name_l:
            return False, 0.0
        if cat in ("flowering", "succulent", "cactus", "vines & trailing", "herb", "outdoor"):
            bonus += 2.0
        if p_light in ("brightIndirect", "strongDirect"):
            bonus += 1.5

    elif location in ("halaman", "halaman_depan", "halaman_belakang", "luar_rumah_lainnya"):
        # Area luar ruangan / halaman: tolak tanaman teduh indoor murni (lowIndirect) & tanaman sangat lembap ruangan
        if p_light == "lowIndirect":
            return False, 0.0
        if p_hum == "veryHigh" and state.get("room_humidity") != "Lembap":
            return False, 0.0
        if p_light == "strongDirect":
            bonus += 3.0
        elif p_light == "brightIndirect" and ("outdoor" in cat or "teres" in desc_l or "luar" in desc_l or "langsung" in sun_l or p_tmax >= 28):
            bonus += 1.5
        else:
            bonus += 0.3

        if location == "halaman_depan" and cat in ("flowering", "palms", "ficus & fig", "outdoor", "premium"):
            bonus += 1.5
        if location == "halaman_belakang" and cat in ("herb", "medicinal", "flowering", "outdoor", "palms"):
            bonus += 1.5

    return True, bonus


def _passes_stated_env_and_prefs(plant: Dict[str, Any], prof: Dict[str, Any], state: Dict[str, Any]) -> Tuple[bool, float]:
    """Saring dan beri skor berdasarkan kondisi lingkungan yang benar-benar disebut + preferensi."""
    p_light = prof["plant_light"]
    p_hum = prof["plant_humidity"]
    p_tmin = prof["plant_temp_min"]
    p_tmax = prof["plant_temp_max"]
    prefs = state.get("preferences") or {}

    name_l = str(plant.get("name", "")).lower()
    cat_l = str(plant.get("category", "")).lower()
    size_l = str(plant.get("size", "")).lower()
    water_l = str(plant.get("water", "")).lower()
    diff_l = str(plant.get("difficulty", "")).lower()
    desc_l = str(plant.get("description", "")).lower()
    bonus = 0.0

    # 1. Filter cahaya eksplisit jika disebut pengguna
    r_light = state.get("room_light")
    if r_light == "Rendah":
        if p_light == "strongDirect":
            return False, 0.0
        if p_light == "lowIndirect":
            bonus += 3.0
        elif p_light == "mediumIndirect":
            bonus += 1.5
        else:
            bonus -= 1.0
    elif r_light == "Sedang":
        if p_light in ("mediumIndirect", "brightIndirect"):
            bonus += 2.5
        elif p_light == "lowIndirect":
            bonus += 1.5
        elif p_light == "strongDirect":
            bonus -= 2.0
    elif r_light == "Tinggi":
        if p_light == "lowIndirect":
            return False, 0.0
        if p_light == "strongDirect":
            bonus += 3.0
        elif p_light == "brightIndirect":
            bonus += 1.5

    # 2. Filter suhu eksplisit jika disebut pengguna
    t_min = state.get("room_temp_min")
    t_max = state.get("room_temp_max")
    if t_min is not None and t_max is not None:
        t_avg = (t_min + t_max) / 2.0
        if t_avg < p_tmin - 3 or t_avg > p_tmax + 3:
            return False, 0.0
        if p_tmin <= t_avg <= p_tmax:
            bonus += 2.5

    # 3. Filter kelembapan eksplisit jika disebut pengguna
    r_hum = state.get("room_humidity")
    if r_hum == "Kering":
        if p_hum in ("high", "veryHigh"):
            return False, 0.0
        if p_hum == "low":
            bonus += 3.0
    elif r_hum == "Sedang":
        if p_hum == "medium":
            bonus += 2.0
        elif p_hum == "veryHigh":
            bonus -= 1.5
    elif r_hum == "Lembap":
        if p_hum in ("high", "veryHigh", "medium"):
            bonus += 2.0
        elif p_hum == "low":
            bonus -= 2.0

    # 4. Preferensi tambahan
    if prefs.get("wants_tree"):
        is_tree = (
            size_l in ("besar", "large")
            or any(k in name_l for k in ("tree", "palm", "ficus", "pine", "bonsai", "rubber", "olive", "bird of paradise", "dracaena", "yucca", "monstera"))
            or cat_l in ("palms", "ficus & fig")
        )
        if not is_tree:
            return False, 0.0
        bonus += 3.0

    if prefs.get("wants_compact"):
        if size_l not in ("kecil", "small", "sedang", "medium"):
            return False, 0.0
        bonus += 1.5

    if prefs.get("heat_tolerant"):
        if p_tmax < 27:
            return False, 0.0
        if p_tmax >= 30:
            bonus += 3.0
        else:
            bonus += 1.0

    if prefs.get("low_water"):
        is_low_water = (
            p_hum == "low"
            or any(k in water_l for k in ("kering tuntas", "10-14", "10 to 14", "12 to 15", "15 to 20", "2 weeks", "10 days", "jarang", "mengering"))
            or cat_l in ("cactus", "succulent")
            or any(k in name_l for k in ("snake", "zz", "jade", "aloe", "cactus", "cast iron", "ponytail", "yucca"))
        )
        if not is_low_water:
            return False, 0.0
        bonus += 3.0

    if prefs.get("easy_care"):
        if any(k in diff_l for k in ("mudah", "easy")):
            bonus += 2.0

    if prefs.get("flowering"):
        if "flower" in cat_l or "bunga" in desc_l or any(k in name_l for k in ("lily", "orchid", "rose", "hibiscus", "marigold", "anthurium", "violet", "begonia", "jasmine")):
            bonus += 2.5
        else:
            return False, 0.0

    if prefs.get("herb"):
        if "herb" in cat_l or "herbal" in desc_l or any(k in name_l for k in ("mint", "basil", "tulsi", "curry", "lavender")):
            bonus += 3.0
        else:
            return False, 0.0

    if prefs.get("budget"):
        price = int(plant.get("price") or 0)
        if price <= 0 or price > int(prefs["budget"]):
            return False, 0.0
        bonus += 1.5

    return True, bonus


def recommend_for_chat_context(
    plants: List[Dict[str, Any]],
    state: Dict[str, Any],
    top_k: int = 4,
) -> Dict[str, Any]:
    """Saring tanaman berdasarkan lokasi spesifik + kondisi + preferensi, lalu urutkan dengan ANN bila lengkap."""
    location = state.get("location", "")
    candidates: List[Tuple[Dict[str, Any], Dict[str, Any], float]] = []

    for p in plants:
        prof = _infer_profile_from_plant_dict(p)
        ok_loc, b_loc = _passes_specific_location(p, prof, location, state)
        if not ok_loc:
            continue
        ok_env, b_env = _passes_stated_env_and_prefs(p, prof, state)
        if not ok_env:
            continue
        candidates.append((p, prof, b_loc + b_env))

    used_ann = False
    recommendations: List[Dict[str, Any]] = []

    if state.get("has_full_env") and candidates:
        # Gunakan model ANN untuk memeringkat kandidat yang sudah disaring lokasi & preferensi
        used_ann = True
        model, preprocessor, label_encoder, feature_order = _load_ann_bundle()
        classes = list(label_encoder.classes_)
        idx_cocok = classes.index("Cocok")
        idx_cukup = classes.index("Cukup cocok")

        rows = []
        for p, prof, _ in candidates:
            rows.append({
                "room_light": state["room_light"],
                "room_humidity": state["room_humidity"],
                "room_temperature": state["room_temperature"],
                "plant_light": prof["plant_light"],
                "plant_humidity": prof["plant_humidity"],
                "room_temp_min": state["room_temp_min"],
                "room_temp_max": state["room_temp_max"],
                "plant_temp_min": prof["plant_temp_min"],
                "plant_temp_max": prof["plant_temp_max"],
            })

        X_tr = preprocessor.transform(pd.DataFrame(rows)[feature_order])
        probs = model.predict(X_tr, verbose=0)
        pred_labels = label_encoder.inverse_transform(np.argmax(probs, axis=1))

        ranked = []
        for (p, prof, bonus), prob_vec, raw_lbl in zip(candidates, probs, pred_labels):
            lbl = str(raw_lbl)
            if lbl == "Tidak cocok":
                continue
            p_cocok = float(prob_vec[idx_cocok])
            p_cukup = float(prob_vec[idx_cukup])
            ann_score = p_cocok if lbl == "Cocok" else (0.5 + 0.45 * p_cukup)
            pct = round(float(max(p_cocok, p_cukup)) * 100, 1)
            ranked.append((
                1 if lbl == "Cocok" else 0,
                ann_score + bonus * 0.05,
                {
                    **p,
                    "match_label": lbl,
                    "match_percent": pct,
                    "plant_light_label": PLANT_LIGHT_LABELS.get(prof["plant_light"], prof["plant_light"]),
                    "plant_humidity_label": PLANT_HUMIDITY_LABELS.get(prof["plant_humidity"], prof["plant_humidity"]),
                    "temp_range": f"{int(round(prof['plant_temp_min']))}–{int(round(prof['plant_temp_max']))}°C",
                },
            ))
        ranked.sort(key=lambda x: (-x[0], -x[1], x[2]["name"]))
        recommendations = [x[2] for x in ranked[:top_k]]
    else:
        # Urutkan berdasarkan kesesuaian lokasi & kondisi parsial yang sudah diketahui (tanpa menebak nilai kosong)
        candidates.sort(key=lambda item: (-item[2], -(1 if int(item[0].get("stock") or 0) > 0 else 0), item[0]["name"]))
        for p, prof, _ in candidates[:top_k]:
            recommendations.append({
                **p,
                "match_label": "",
                "match_percent": None,
                "plant_light_label": PLANT_LIGHT_LABELS.get(prof["plant_light"], prof["plant_light"]),
                "plant_humidity_label": PLANT_HUMIDITY_LABELS.get(prof["plant_humidity"], prof["plant_humidity"]),
                "temp_range": f"{int(round(prof['plant_temp_min']))}–{int(round(prof['plant_temp_max']))}°C",
            })

    return {
        "recommendations": recommendations,
        "total_matched": len(candidates),
        "used_ann": used_ann,
        "missing_env": state.get("missing_env", []),
    }

