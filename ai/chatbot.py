"""Logika chatbot interaktif toko tanaman.

Modul ini berjalan lokal tanpa API eksternal berbayar. Mendukung:
- Pemahaman lokasi penempatan spesifik (dapur, ruang tamu, kamar tidur, kamar mandi,
  teras, balkon, halaman depan/belakang/rumah, dll.)
- Ekstraksi kondisi cahaya, suhu (°C), kelembapan (%) dari bahasa sehari-hari tanpa menebak
- Konteks percakapan multi-giliran (mempertahankan lokasi, kondisi, & preferensi sebelumnya)
- Penyaringan berbasis karakteristik 318 tanaman dan pemeringkatan ANN dari folder ai_models
- Pertanyaan perawatan tanaman, gejala penyakit, perbandingan, keranjang, dan pembayaran
"""

from __future__ import annotations

import difflib
import re
from typing import Any, Dict, Iterable, List, Optional, Tuple

from ai.plant_recommender import (
    parse_chat_environment_state,
    recommend_for_chat_context,
)

STOP_WORDS = {
    "a", "an", "and", "are", "as", "at", "be", "best", "buy", "can", "do", "for", "give",
    "good", "help", "how", "i", "in", "is", "it", "me", "my", "need", "of", "on", "or",
    "plant", "plants", "please", "should", "show", "suggest", "tell", "the", "this", "to",
    "u", "want", "what", "which", "with", "you", "your",
    "ada", "apa", "apakah", "area", "atau", "bagaimana", "bagi", "bagus", "balkon", "bantu",
    "banyak", "belakang", "beli", "beri", "besar", "buat", "cahaya", "cara", "cari", "coba",
    "cocok", "dalam", "dan", "dapur", "dari", "dengan", "depan", "derajat", "di", "dingin",
    "disiram", "dong", "halaman", "ini", "itu", "jam", "jarang", "juga", "kalau", "kamar",
    "kamu", "ke", "kecil", "kelembaban", "kelembapan", "kena", "kering", "kurang", "langsung",
    "lembab", "lembap", "lokasi", "luar", "mana", "mandi", "matahari", "mau", "minta", "mohon",
    "mudah", "nya", "paling", "panas", "pekarangan", "perlu", "persen", "pohon", "rawat",
    "redup", "rekomendasi", "ruang", "ruangan", "rumah", "saran", "saya", "sebaiknya", "sedang",
    "sejuk", "sekitar", "selama", "sering", "sinar", "suhu", "tahan", "taman", "tampilkan",
    "tamu", "tanaman", "teduh", "tentang", "terang", "teras", "terkena", "terlalu", "tidak",
    "tidur", "tinggi", "tolong", "untuk", "yang",
}

SYMPTOM_KNOWLEDGE = [
    {
        "keys": ("yellow", "yellowing", "pale", "chlorosis", "kuning", "menguning", "pucat"),
        "title": "Daun menguning",
        "advice": (
            "Daun menguning umumnya disebabkan oleh penyiraman berlebihan, drainase kurang lancar, cahaya terlalu minim, "
            "atau kekurangan nutrisi. Periksa apakah 2 cm bagian atas tanah masih basah sebelum menyiram kembali, "
            "pastikan lubang drainase pot tidak tersumbat, dan pindahkan tanaman ke area bercahaya terang tidak langsung."
        ),
    },
    {
        "keys": ("brown", "tips", "edge", "crispy", "burn", "coklat", "cokelat", "ujung", "kering", "gosong", "terbakar"),
        "title": "Ujung daun coklat atau kering",
        "advice": (
            "Ujung daun yang mengering kecokelatan biasanya menandakan kelembapan udara rendah, penyiraman tidak teratur, "
            "kelebihan pupuk, atau paparan sinar matahari langsung yang terlalu terik. Pangkas bagian yang kering saja, "
            "siram secukupnya saat media mulai kering, dan hindarkan tanaman dalam ruangan dari terik matahari siang."
        ),
    },
    {
        "keys": ("spot", "spots", "black", "fungal", "blight", "lesion", "bercak", "bintik", "hitam", "jamur", "busuk"),
        "title": "Bercak pada daun",
        "advice": (
            "Bercak daun bisa disebabkan oleh infeksi jamur atau bakteri, terutama bila daun terlalu sering basah. "
            "Buang daun yang terdampak parah, perbaiki sirkulasi udara, siram langsung ke media tanam (jangan membasahi daun), "
            "dan pisahkan sementara dari tanaman lain selama beberapa hari."
        ),
    },
    {
        "keys": ("droop", "drooping", "wilting", "wilt", "soft", "layu", "lemas", "terkulai", "lunak"),
        "title": "Tanaman layu atau terkulai",
        "advice": (
            "Tanaman layu dapat terjadi akibat kekurangan air maupun kelebihan air. Raba media tanam terlebih dahulu: "
            "jika terasa kering sekali, siram perlahan secara merata; jika terasa becek dan lembek, hentikan penyiraman dan perbaiki drainase."
        ),
    },
    {
        "keys": ("pest", "bugs", "insect", "mealy", "aphid", "whitefly", "mites", "hama", "kutu", "serangga", "ulat", "tungau"),
        "title": "Serangan hama tanaman",
        "advice": (
            "Untuk mengatasi hama umum, pisahkan tanaman yang terinfeksi, bersihkan permukaan daun dengan kain lembap, "
            "lalu semprotkan larutan minyak nimba (neem oil) dosis ringan pada sore hari. Ulangi seminggu sekali hingga hama berkurang."
        ),
    },
]

CATEGORY_HINTS = {
    "indoor": ("indoor", "dalam rumah", "dalam ruangan"),
    "outdoor": ("outdoor", "luar rumah", "luar ruangan"),
    "flowering": ("flower", "flowers", "flowering", "bunga", "berbunga"),
    "herb": ("herb", "kitchen", "cooking", "mint", "curry", "basil", "herbal", "bumbu"),
    "succulent": ("succulent", "cactus", "sukulen", "kaktus"),
    "medicinal": ("medicinal", "medicine", "health", "tulsi", "aloe", "obat", "kesehatan"),
    "premium": ("premium", "gift", "bonsai", "luxury", "hadiah", "kado", "mewah"),
}

BENEFIT_HINTS = {
    "beginner": ("beginner", "easy", "low maintenance", "pemula", "mudah", "gampang", "simpel"),
    "air": ("air", "oxygen", "purify", "udara", "oksigen", "segar", "asri"),
    "gift": ("gift", "present", "birthday", "hadiah", "kado", "ulang tahun"),
    "budget": ("cheap", "budget", "affordable", "under", "below", "murah", "terjangkau", "hemat", "bawah", "maksimal"),
}

SUGGESTION_BANK = {
    "start": [
        "Tanaman untuk ruang tamu",
        "Tanaman untuk dapur yang tidak terlalu terkena matahari",
        "Pohon untuk halaman rumah yang panas",
        "Mengapa daun menguning?",
    ],
    "care": ["Kebutuhan cahaya matahari", "Media tanam yang tepat", "Tips pemupukan", "Tanaman untuk ruang tamu"],
    "shop": ["Yang tahan suhu panas dan jarang disiram", "Harga di bawah Rp50.000", "Bantuan checkout", "Metode pembayaran"],
    "disease": ["Ujung daun kecokelatan", "Ada bercak hitam di daun", "Buka Cek Penyakit", "Penanganan hama daun"],
}


def _format_rp(price: Any) -> str:
    if price is None or price == "":
        return "informasi harga belum tersedia"
    try:
        amount = int(price)
    except (TypeError, ValueError):
        return "informasi harga belum tersedia"
    if amount <= 0:
        return "informasi harga belum tersedia"
    return "Rp" + f"{amount:,}".replace(",", ".")


def _normalise(text: str) -> str:
    text = (text or "").lower()
    text = re.sub(r"[^a-z0-9₹\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def _tokens(text: str) -> List[str]:
    return [t for t in _normalise(text).split() if t and t not in STOP_WORDS]


def _money_limit(text: str) -> Optional[int]:
    cleaned = re.sub(r"(\d)\.(\d{3})", r"\1\2", text or "")
    match = re.search(
        r"(?:under|below|less than|upto|up to|within|budget|di bawah|bawah|kurang dari|maksimal|maks|anggaran|rp\.?|idr|₹|rs\.?|rupees?)\s*(\d{2,7})",
        cleaned,
        re.I,
    )
    if not match:
        match = re.search(r"(\d{2,7})\s*(?:budget|anggaran|rupiah|rp|idr|rupees?|rs\.?|₹)", cleaned, re.I)
    return int(match.group(1)) if match else None


def _plant_lookup(plants: List[Dict[str, Any]], plant_id: Optional[int]) -> Optional[Dict[str, Any]]:
    if not plant_id:
        return None
    for plant in plants:
        if int(plant["id"]) == int(plant_id):
            return plant
    return None


def _find_exact_plant_mentions(message: str, plants: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Cari penyebutan nama tanaman yang cocok persis sebagai kata utuh."""
    text = _normalise(message)
    if not text:
        return []
    found: List[Dict[str, Any]] = []
    # Urutkan dari nama terpanjang agar varian spesifik (mis. "Snake Plant") lebih dulu cocok
    sorted_plants = sorted(plants, key=lambda p: len(p.get("name", "")), reverse=True)
    for plant in sorted_plants:
        name = _normalise(plant["name"])
        if len(name) < 4:
            continue
        if re.search(rf"\b{re.escape(name)}\b", text):
            found.append(plant)
            if len(found) >= 3:
                break
    return found


def _find_plant_mentions(message: str, plants: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    exact = _find_exact_plant_mentions(message, plants)
    if exact:
        return exact

    text = _normalise(message)
    words = [w for w in _tokens(message) if len(w) >= 5]
    if not words:
        return []

    candidates: List[Tuple[float, Dict[str, Any]]] = []
    for plant in plants:
        name = _normalise(plant["name"])
        name_words = [nw for nw in name.split() if len(nw) >= 5]
        score = difflib.SequenceMatcher(None, text, name).ratio()
        for word in words:
            score = max(score, difflib.SequenceMatcher(None, word, name).ratio())
            if name_words:
                score = max(score, max(difflib.SequenceMatcher(None, word, n).ratio() for n in name_words))
        if score >= 0.86:
            candidates.append((score, plant))

    candidates.sort(reverse=True, key=lambda item: item[0])
    return [plant for _, plant in candidates[:2]]


def _category_from_message(text: str) -> Optional[str]:
    normal = _normalise(text)
    for category, hints in CATEGORY_HINTS.items():
        if any(hint in normal for hint in hints):
            return category
    return None


def _matches_hint(text: str, hint_group: Iterable[str]) -> bool:
    normal = _normalise(text)
    return any(hint in normal for hint in hint_group)


def _score_plant(plant: Dict[str, Any], message: str, budget: Optional[int], category: Optional[str]) -> int:
    text = _normalise(message)
    score = 0
    searchable = _normalise(" ".join([
        plant.get("name", ""), plant.get("category", ""), plant.get("benefits", ""),
        plant.get("description", ""), plant.get("difficulty", ""), plant.get("sunlight", ""),
        plant.get("water", ""), plant.get("soil", ""), plant.get("size", ""),
    ]))
    for token in _tokens(text):
        if token in searchable:
            score += 2
    if category and category in plant.get("category", "").lower():
        score += 8
    if budget and int(plant.get("price") or 0) > 0 and int(plant.get("price", 0)) <= budget:
        score += 8
    if _matches_hint(text, BENEFIT_HINTS["beginner"]):
        if "easy" in plant.get("difficulty", "").lower() or "mudah" in plant.get("difficulty", "").lower():
            score += 7
    if _matches_hint(text, BENEFIT_HINTS["gift"]):
        if plant.get("category", "").lower() in {"premium", "flowering", "indoor"}:
            score += 5
    if int(plant.get("stock", 0)) > 0:
        score += 1
    return score


def _recommend(plants: List[Dict[str, Any]], message: str, limit: int = 4) -> List[Dict[str, Any]]:
    budget = _money_limit(message)
    category = _category_from_message(message)
    scored = [(_score_plant(plant, message, budget, category), plant) for plant in plants]
    scored = [(score, plant) for score, plant in scored if score > 0]
    if not scored:
        defaults = [p for p in plants if p.get("name") in {"Money Plant", "Snake Plant", "Aloe Vera", "Jade Plant"}]
        return defaults[:limit] if defaults else plants[:limit]
    scored.sort(key=lambda item: (-item[0], int(item[1].get("price") or 0)))
    return [plant for _, plant in scored[:limit]]


def _plant_card(plant: Dict[str, Any]) -> Dict[str, Any]:
    if plant.get("match_label"):
        subtitle = f"{plant['match_label']} ({plant['match_percent']}%) • {plant.get('plant_light_label', plant.get('sunlight', ''))}"
    elif plant.get("plant_light_label"):
        subtitle = f"{plant['plant_light_label']} • {plant.get('temp_range', '')}"
    else:
        subtitle = f"Perawatan {plant.get('difficulty', 'Mudah')} • {plant.get('sunlight', 'Cahaya tidak langsung')}"

    return {
        "id": plant["id"],
        "name": plant["name"],
        "price": plant["price"],
        "stock": plant.get("stock", 0),
        "emoji": plant.get("emoji") or plant.get("image_emoji") or "🌿",
        "image_url": plant.get("image_url") or "",
        "category": plant.get("category", "Tanaman"),
        "subtitle": subtitle,
        "url": f"/plant/{plant['id']}",
    }


def _care_reply(plant: Dict[str, Any], message: str) -> str:
    text = _normalise(message)
    name = plant["name"]
    price_str = _format_rp(plant.get("price"))
    if any(word in text for word in ("water", "watering", "drink", "siram", "menyiram", "air", "minum")):
        return f"Untuk {name}, panduan penyiraman: {plant['water']}. Sebelum menyiram, sentuh lapisan atas tanah; siram hanya jika terasa kering."
    if any(word in text for word in ("sun", "light", "sunlight", "shade", "matahari", "cahaya", "sinar", "teduh")):
        return f"Untuk {name}, kebutuhan cahaya: {plant['sunlight']}. Hindari paparan sinar matahari terik mendadak terutama untuk tanaman dalam ruangan."
    if any(word in text for word in ("soil", "pot", "mix", "repot", "tanah", "media", "ganti pot")):
        return f"Untuk {name}, kebutuhan media tanam: {plant['soil']}. Gunakan pot dengan lubang drainase agar akar tidak tergenang air."
    if any(word in text for word in ("fertilizer", "fertiliser", "compost", "feed", "pupuk", "kompos", "nutrisi")):
        return f"Untuk {name}, panduan pemupukan: {plant['fertilizer']}. Hindari pemupukan berlebihan saat cuaca sangat panas atau segera setelah pindah pot."
    if any(word in text for word in ("price", "cost", "rate", "stock", "available", "harga", "biaya", "stok", "tersedia")):
        return f"{name} memiliki harga {price_str} dengan stok saat ini {plant.get('stock', 0)} unit, termasuk dalam kategori {plant.get('category', 'Tanaman')}."
    return (
        f"{name} termasuk tanaman dengan tingkat perawatan {plant.get('difficulty', 'Mudah')}. {plant.get('description', '')} "
        f"Ringkasan perawatan: cahaya {plant['sunlight']}; penyiraman {plant['water']}; media tanam: {plant['soil']}; pupuk: {plant['fertilizer']}. "
        f"Harga: {price_str}."
    )


def _disease_reply(message: str) -> Tuple[str, List[str]]:
    text = _normalise(message)
    matched = [item for item in SYMPTOM_KNOWLEDGE if any(key in text for key in item["keys"])]
    if matched:
        item = matched[0]
        return (
            f"Kemungkinan gejala: {item['title']}. {item['advice']} Untuk hasil lebih akurat, buka halaman Cek Penyakit lalu unggah foto daun yang jelas.",
            SUGGESTION_BANK["disease"],
        )
    return (
        "Ceritakan gejala yang terlihat pada daun, misalnya daun menguning, ujung kering kecokelatan, bercak hitam, layu, hama, atau akar lunak. "
        "Anda juga dapat menggunakan fitur Cek Penyakit untuk mengunggah foto daun dan mendapatkan analisis visual.",
        SUGGESTION_BANK["disease"],
    )


def _compare_reply(plants: List[Dict[str, Any]]) -> str:
    a, b = plants[:2]
    return (
        f"Perbandingan: {a['name']} berharga {_format_rp(a.get('price'))}, membutuhkan {a['sunlight']} dan penyiraman {a['water']}. "
        f"Sementara itu, {b['name']} berharga {_format_rp(b.get('price'))}, membutuhkan {b['sunlight']} dan penyiraman {b['water']}. "
        f"Pilih {a['name']} jika Anda menyukai manfaat {a.get('benefits', '').lower()}; atau pilih {b['name']} jika menginginkan {b.get('benefits', '').lower()}."
    )


def _format_env_summary(state: Dict[str, Any]) -> str:
    bits: List[str] = []
    if state.get("location_label"):
        bits.append(f"lokasi {state['location_label']}")
    if state.get("light_detail"):
        ld = state["light_detail"].lower()
        bits.append(ld if ld.startswith("cahaya") else f"cahaya {ld}")
    if state.get("temp_detail"):
        bits.append(f"suhu {state['temp_detail']}")
    if state.get("humidity_detail"):
        bits.append(f"kelembapan {state['humidity_detail']}")

    prefs = state.get("preferences") or {}
    pref_labels = []
    if prefs.get("wants_tree"):
        pref_labels.append("jenis pohon/tanaman besar")
    if prefs.get("wants_compact"):
        pref_labels.append("ukuran ringkas")
    if prefs.get("heat_tolerant"):
        pref_labels.append("tahan suhu panas")
    if prefs.get("low_water"):
        pref_labels.append("tidak perlu sering disiram")
    if prefs.get("easy_care"):
        pref_labels.append("mudah dirawat")
    if prefs.get("flowering"):
        pref_labels.append("tanaman berbunga")
    if prefs.get("herb"):
        pref_labels.append("tanaman herbal")
    if prefs.get("budget"):
        pref_labels.append(f"maksimal {_format_rp(prefs['budget'])}")
    if pref_labels:
        bits.append("kriteria " + ", ".join(pref_labels))
    return ", ".join(bits)


def _build_missing_env_prompt(missing_env: List[str]) -> Tuple[str, List[str]]:
    label_map = {
        "lokasi": "lokasi penempatan (mis. dapur, ruang tamu, kamar tidur, kamar mandi, teras, balkon, atau halaman)",
        "cahaya": "intensitas cahaya (redup, sedang/tidak langsung, atau matahari langsung)",
        "suhu": "suhu lingkungan (dalam °C)",
        "kelembapan": "kelembapan udara (dalam %)",
    }
    missing_txt = ", ".join(label_map.get(m, m) for m in missing_env)
    question = (
        f"Agar model ANN dapat menilai kecocokan lebih tepat tanpa menebak kondisi Anda, "
        f"mohon sebutkan juga {missing_txt}."
    )
    suggestions: List[str] = []
    if "cahaya" in missing_env and "suhu" not in missing_env and "kelembapan" not in missing_env:
        suggestions = ["Cahaya redup", "Cahaya terang tidak langsung", "Terkena sinar matahari langsung", "Yang tahan suhu panas"]
    elif "suhu" in missing_env and "kelembapan" in missing_env:
        suggestions = ["Suhu 24°C kelembapan 70%", "Suhu 30°C kelembapan 60%", "Suhu 21°C kelembapan 50%", "Yang tahan panas dan jarang disiram"]
    elif "suhu" in missing_env:
        suggestions = ["Suhu sekitar 24°C", "Suhu sekitar 30°C", "Ruangan ber-AC 20°C", "Yang mudah dirawat"]
    elif "kelembapan" in missing_env:
        suggestions = ["Kelembapan 65%", "Kelembapan 50%", "Kelembapan 75%", "Tidak perlu sering disiram"]
    else:
        suggestions = SUGGESTION_BANK["shop"]
    return question, suggestions


def generate_chat_response(message: str, plants: List[Dict[str, Any]], context: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Mengembalikan respons terstruktur untuk asisten chatbot tanaman."""
    context = dict(context or {})
    raw = message or ""
    text = _normalise(raw)
    reply: str
    cards: List[Dict[str, Any]] = []
    suggestions: List[str] = SUGGESTION_BANK["start"]
    intent = "general"

    if not text:
        return {
            "reply": "Silakan ketik atau ucapkan pertanyaan Anda. Saya dapat merekomendasikan tanaman sesuai lokasi rumah atau halaman, menjelaskan perawatan, gejala penyakit, dan pembayaran.",
            "speak": "Silakan ketik atau ucapkan pertanyaan Anda.",
            "intent": "empty",
            "suggestions": SUGGESTION_BANK["start"],
            "cards": [],
            "context": context,
        }

    exact_plant_mentions = _find_exact_plant_mentions(raw, plants)
    fuzzy_plant_mentions = exact_plant_mentions or _find_plant_mentions(raw, plants)
    previous_plant = _plant_lookup(plants, context.get("last_plant_id"))
    prev_env_state = context.get("env_state") or {}
    env_state = parse_chat_environment_state(raw, prev_state=prev_env_state)

    is_env_followup = bool(
        prev_env_state.get("location")
        and (
            env_state["has_new_location_or_env"]
            or any(
                w in text
                for w in (
                    "yang ", "tambahkan", "tahan", "jarang", "sering", "siram", "suhu",
                    "kelembap", "kelembab", "cahaya", "matahari", "murah", "bawah", "pohon",
                    "berbunga", "herbal", "kecil", "besar",
                )
            )
        )
    )

    care_follow_up = previous_plant and (not is_env_followup) and any(
        word in text
        for word in (
            "water", "watering", "sun", "light", "soil", "fertilizer", "price", "cost", "stock", "care",
            "about it", "this plant", "menyiram", "tanah", "pupuk", "harga", "biaya", "stok",
            "perawatan", "rawat", "tanaman ini",
        )
    )

    if any(greet in text.split() for greet in ("hi", "hello", "hey", "namaste", "halo", "hai", "selamat")):
        intent = "greeting"
        reply = (
            "Halo! Saya asisten tanaman pintar Anda. Anda bisa menanyakan rekomendasi tanaman sesuai lokasi spesifik seperti: "
            "'Tanaman untuk dapur yang tidak terlalu terkena matahari', 'Saya mau pohon untuk halaman rumah yang panas', "
            "atau 'Tanaman untuk kamar dengan suhu 24°C dan kelembapan 70%'."
        )
        suggestions = SUGGESTION_BANK["start"]

    elif any(phrase in text for phrase in ("bersihkan kriteria", "reset kriteria", "mulai ulang")):
        intent = "reset"
        context.pop("env_state", None)
        reply = "Kriteria lokasi dan kondisi lingkungan telah diatur ulang. Silakan sebutkan lokasi serta kondisi baru yang Anda inginkan."
        suggestions = SUGGESTION_BANK["start"]

    elif any(word in text for word in ("payment", "razorpay", "upi", "card", "online pay", "cod", "cash", "bayar", "pembayaran", "tunai", "transfer")):
        intent = "payment"
        reply = (
            "Dukungan pembayaran: Metode Bayar di Tempat (COD) langsung aktif pada proyek ini. Pembayaran online Razorpay juga telah siap digunakan "
            "dengan mata uang IDR setelah Anda menambahkan kunci API pada berkas .env lalu memulai ulang server Flask."
        )
        suggestions = ["Cara checkout?", "Lihat keranjang", "Tanaman untuk ruang tamu", "Pengaturan pembayaran"]

    elif any(word in text for word in ("cart", "checkout", "order", "delivery", "shipping", "address", "keranjang", "pesan", "pesanan", "kirim", "ongkir", "alamat")):
        intent = "order_help"
        reply = (
            "Alur pemesanan: buka halaman Katalog Tanaman, klik Tambah, periksa jumlah di Keranjang, lalu lanjutkan ke halaman Pembayaran. "
            "Pesanan di atas Rp150.000 mendapatkan gratis ongkos kirim (di bawahnya Rp15.000)."
        )
        suggestions = ["Tanaman untuk ruang tamu", "Metode pembayaran", "Tanaman di bawah Rp50.000", "Cara merawat Snake Plant"]

    elif any(word in text for word in ("disease", "sick", "infection", "yellow", "brown", "spots", "spot", "pest", "wilting", "drooping", "fungal", "leaf problem", "penyakit", "sakit", "infeksi", "kuning", "menguning", "coklat", "cokelat", "bercak", "hama", "layu", "jamur", "masalah daun")):
        intent = "disease"
        reply, suggestions = _disease_reply(raw)
        if exact_plant_mentions:
            context["last_plant_id"] = exact_plant_mentions[0]["id"]

    elif ("compare" in text or " vs " in f" {text} " or " versus " in text or "banding" in text) and len(fuzzy_plant_mentions) >= 2:
        intent = "compare"
        reply = _compare_reply(fuzzy_plant_mentions)
        context["last_plant_id"] = fuzzy_plant_mentions[0]["id"]
        cards = [_plant_card(p) for p in fuzzy_plant_mentions[:2]]
        suggestions = ["Mana yang lebih mudah?", "Tanaman untuk ruang tamu", "Tips perawatan", "Bantuan checkout"]

    elif (exact_plant_mentions and not env_state["has_new_location_or_env"]) or (care_follow_up and not env_state["has_new_location_or_env"]):
        intent = "plant_care"
        plant = exact_plant_mentions[0] if exact_plant_mentions else previous_plant
        context["last_plant_id"] = plant["id"]
        reply = _care_reply(plant, raw)
        cards = [_plant_card(plant)]
        suggestions = SUGGESTION_BANK["care"]

    elif env_state["has_new_location_or_env"] or is_env_followup:
        intent = "location_recommendation"
        context["env_state"] = env_state
        rec_res = recommend_for_chat_context(plants, env_state, top_k=4)
        recs = rec_res["recommendations"]
        cards = [_plant_card(p) for p in recs]
        if recs:
            context["last_plant_id"] = recs[0]["id"]

        summary_criteria = _format_env_summary(env_state) or "kriteria Anda"
        names = ", ".join(p["name"] for p in recs[:4])

        if not recs:
            reply = (
                f"Berdasarkan {summary_criteria}, belum ditemukan tanaman yang memenuhi seluruh syarat tersebut secara bersamaan. "
                "Coba ubah salah satu preferensi (misalnya kelonggaran ukuran atau frekuensi siram) atau sebutkan kondisi lingkungan yang lebih rinci."
            )
            suggestions = ["Tanaman untuk ruang tamu", "Tanaman untuk halaman rumah", "Bersihkan kriteria"]
        elif rec_res["used_ann"]:
            top_detail = ", ".join(f"{p['name']} ({p['match_label']} {p['match_percent']}%)" for p in recs[:3])
            reply = (
                f"Berdasarkan {summary_criteria}, berikut hasil penyaringan dan pemeringkatan model ANN dari {rec_res['total_matched']} kandidat yang sesuai: "
                f"{top_detail}. Anda dapat melihat detail atau menambahkannya ke keranjang pada kartu di bawah."
            )
            suggestions = ["Yang tahan suhu panas", "Tidak perlu sering disiram", "Harga di bawah Rp50.000", "Lihat katalog lengkap"]
        else:
            missing_q, dyn_suggestions = _build_missing_env_prompt(rec_res["missing_env"])
            reply = (
                f"Berdasarkan {summary_criteria}, saya menyaring {rec_res['total_matched']} tanaman yang paling sesuai karakteristiknya, antara lain: {names}. "
                f"{missing_q}"
            )
            suggestions = dyn_suggestions

    elif fuzzy_plant_mentions:
        intent = "plant_care"
        plant = fuzzy_plant_mentions[0]
        context["last_plant_id"] = plant["id"]
        reply = _care_reply(plant, raw)
        cards = [_plant_card(plant)]
        suggestions = SUGGESTION_BANK["care"]

    elif any(
        word in text
        for word in (
            "recommend", "suggest", "which", "show", "available", "list", "under", "below", "budget", "beginner",
            "flower", "herb", "succulent", "medicinal", "gift", "air",
            "rekomendasi", "rekomendasikan", "saran", "sarankan", "mana", "tampilkan", "tersedia", "daftar",
            "bawah", "kurang", "anggaran", "murah", "pemula", "bunga", "herbal", "sukulen", "obat", "kado", "hadiah",
        )
    ):
        intent = "recommendation"
        recommended = _recommend(plants, raw, limit=4)
        cards = [_plant_card(p) for p in recommended]
        if recommended:
            context["last_plant_id"] = recommended[0]["id"]
        budget = _money_limit(raw)
        category = _category_from_message(raw)
        intro_bits = []
        if category:
            intro_bits.append(f"kategori {category}")
        if budget:
            intro_bits.append(f"dengan harga di bawah {_format_rp(budget)}")
        intro = " ".join(intro_bits) if intro_bits else "pilihan tanaman yang populer"
        names = ", ".join(p["name"] for p in recommended[:4])
        reply = (
            f"Berikut rekomendasi {intro}: {names}. "
            "Jika ingin rekomendasi lebih akurat sesuai tempat tinggal Anda, sebutkan lokasi penempatan (mis. ruang tamu, dapur, kamar mandi, teras, atau halaman) beserta cahaya, suhu (°C), dan kelembapan (%)."
        )
        suggestions = SUGGESTION_BANK["start"]

    elif any(word in text for word in ("reminder", "schedule", "notify", "watering time", "pengingat", "jadwal", "ingatkan", "waktu siram")):
        intent = "reminder"
        reply = (
            "Untuk membuat pengingat penyiraman, buka menu Pengingat di bilah navigasi atas atau alamat /reminders, "
            "lalu masukkan nama tanaman dan tanggal penyiraman agar tersimpan di browser Anda."
        )
        suggestions = ["Penyiraman Snake Plant", "Perawatan Aloe Vera", "Tanaman untuk ruang tamu", "Tips pemupukan"]

    elif any(word in text for word in ("admin", "dashboard", "login", "stock", "add plant", "delete plant", "dasbor", "masuk", "stok", "tambah tanaman", "hapus tanaman")):
        intent = "admin_help"
        reply = (
            "Panel Admin dapat diakses melalui tombol Admin di bilah navigasi atas. Setelah masuk, admin dapat menambah, mengubah, "
            "dan menghapus data tanaman serta memantau pesanan terbaru dan permintaan tanaman."
        )
        suggestions = ["Cara checkout?", "Tanaman untuk ruang tamu", "Metode pembayaran", "Tanaman di bawah Rp50.000"]

    else:
        recommended = _recommend(plants, raw, limit=3)
        cards = [_plant_card(p) for p in recommended]
        reply = (
            "Saya dapat membantu rekomendasi tanaman sesuai lokasi dan kondisi lingkungan rumah atau halaman Anda, perawatan tanaman, gejala penyakit daun, keranjang, dan pembayaran. "
            "Coba ketik misalnya: 'Tanaman untuk kamar tidur dengan suhu 24°C, cahaya redup, dan kelembapan 60%'."
        )
        suggestions = SUGGESTION_BANK["start"]

    return {
        "reply": reply,
        "speak": reply[:260],
        "intent": intent,
        "suggestions": suggestions,
        "cards": cards,
        "context": context,
    }


def ask(msg: str) -> str:
    return generate_chat_response(msg, [], {})["reply"]
