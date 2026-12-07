"""Logika chatbot interaktif toko tanaman.

Modul ini sengaja berjalan secara lokal tanpa API eksternal berbayar agar proyek
berfungsi offline di localhost. Menggunakan deteksi intensi ringan, pencocokan nama
tanaman (fuzzy matching), konteks percakapan, dan pengambilan produk dari basis data.
"""

from __future__ import annotations

import difflib
import re
from typing import Any, Dict, Iterable, List, Optional, Tuple

STOP_WORDS = {
    "a", "an", "and", "are", "as", "at", "be", "best", "buy", "can", "do", "for", "give",
    "good", "help", "how", "i", "in", "is", "it", "me", "my", "need", "of", "on", "or",
    "plant", "plants", "please", "should", "show", "suggest", "tell", "the", "this", "to",
    "u", "want", "what", "which", "with", "you", "your",
    "ada", "apa", "apakah", "atau", "bagaimana", "bagi", "bagus", "bantu", "beli", "beri",
    "buat", "cara", "cari", "coba", "dan", "dari", "dengan", "di", "dong", "ini", "itu",
    "juga", "kalau", "kamu", "ke", "mana", "mau", "minta", "mohon", "nya", "rekomendasi",
    "saran", "saya", "sebaiknya", "tampilkan", "tanaman", "tentang", "tolong", "untuk", "yang",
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
    "indoor": ("indoor", "room", "bedroom", "office", "desk", "home", "inside", "dalam ruangan", "ruangan", "kamar", "kantor", "meja", "rumah"),
    "outdoor": ("outdoor", "balcony", "garden", "terrace", "outside", "sunny", "luar ruangan", "luar", "balkon", "taman", "teras", "halaman"),
    "flowering": ("flower", "flowers", "flowering", "colour", "color", "decorative", "bunga", "berbunga", "warna"),
    "herb": ("herb", "kitchen", "cooking", "mint", "curry", "basil", "herbal", "dapur", "masak", "bumbu"),
    "succulent": ("succulent", "cactus", "low water", "less water", "sukulen", "kaktus", "hemat air", "jarang siram"),
    "medicinal": ("medicinal", "medicine", "health", "ayurvedic", "tulsi", "aloe", "obat", "kesehatan", "jamu", "lidah buaya"),
    "premium": ("premium", "gift", "bonsai", "luxury", "hadiah", "kado", "mewah", "koleksi"),
}

BENEFIT_HINTS = {
    "beginner": ("beginner", "easy", "low maintenance", "low-maintenance", "new", "first", "pemula", "mudah", "gampang", "simpel"),
    "air": ("air", "oxygen", "purify", "purifier", "pollution", "udara", "oksigen", "segar", "asri"),
    "gift": ("gift", "present", "birthday", "anniversary", "hadiah", "kado", "ulang tahun", "suvenir"),
    "budget": ("cheap", "budget", "affordable", "low price", "under", "below", "less than", "murah", "terjangkau", "hemat", "bawah", "maksimal"),
}

SUGGESTION_BANK = {
    "start": [
        "Rekomendasi tanaman untuk pemula",
        "Tanaman di bawah Rp50.000",
        "Seberapa sering menyiram Snake Plant?",
        "Mengapa daun menguning?",
    ],
    "care": ["Kebutuhan cahaya matahari", "Media tanam yang tepat", "Tips pemupukan", "Lihat tanaman serupa"],
    "shop": ["Rekomendasi tanaman indoor", "Tampilkan tanaman berbunga", "Bantuan checkout", "Metode pembayaran"],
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


def _format_rp_speak(price: Any) -> str:
    if price is None or price == "":
        return "informasi harga belum tersedia"
    try:
        amount = int(price)
    except (TypeError, ValueError):
        return "informasi harga belum tersedia"
    if amount <= 0:
        return "informasi harga belum tersedia"
    return f"{amount} rupiah"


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


def _find_plant_mentions(message: str, plants: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    text = _normalise(message)
    compact = text.replace(" ", "")
    found: List[Dict[str, Any]] = []

    for plant in plants:
        name = _normalise(plant["name"])
        if not name:
            continue
        if name in text or name.replace(" ", "") in compact:
            found.append(plant)

    if found:
        return found

    words = _tokens(message)
    if not words:
        return []

    candidates: List[Tuple[float, Dict[str, Any]]] = []
    for plant in plants:
        name = _normalise(plant["name"])
        name_words = name.split()
        score = difflib.SequenceMatcher(None, text, name).ratio()
        for word in words:
            score = max(score, difflib.SequenceMatcher(None, word, name).ratio())
            score = max(score, max((difflib.SequenceMatcher(None, word, n).ratio() for n in name_words), default=0))
        if score >= 0.72:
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
        if "easy" in plant.get("difficulty", "").lower() or "mudah" in plant.get("difficulty", "").lower() or "low" in plant.get("description", "").lower():
            score += 7
    if _matches_hint(text, BENEFIT_HINTS["air"]):
        if "air" in plant.get("benefits", "").lower() or "oxygen" in plant.get("benefits", "").lower() or "udara" in plant.get("benefits", "").lower():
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
    return {
        "id": plant["id"],
        "name": plant["name"],
        "price": plant["price"],
        "stock": plant.get("stock", 0),
        "emoji": plant.get("emoji") or plant.get("image_emoji") or "🌿",
        "image_url": plant.get("image_url") or "",
        "category": plant.get("category", "Tanaman"),
        "subtitle": f"Perawatan {plant.get('difficulty', 'Mudah')} • {plant.get('sunlight', 'Cahaya tidak langsung')}",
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


def generate_chat_response(message: str, plants: List[Dict[str, Any]], context: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Mengembalikan respons terstruktur untuk asisten chatbot tanaman."""
    context = context or {}
    raw = message or ""
    text = _normalise(raw)
    reply: str
    cards: List[Dict[str, Any]] = []
    suggestions: List[str] = SUGGESTION_BANK["start"]
    intent = "general"

    if not text:
        return {
            "reply": "Silakan ketik atau ucapkan pertanyaan Anda. Saya dapat merekomendasikan tanaman, menjelaskan perawatan, gejala penyakit, keranjang, dan pembayaran.",
            "speak": "Silakan ketik atau ucapkan pertanyaan Anda.",
            "intent": "empty",
            "suggestions": SUGGESTION_BANK["start"],
            "cards": [],
            "context": context,
        }

    plant_mentions = _find_plant_mentions(raw, plants)
    previous_plant = _plant_lookup(plants, context.get("last_plant_id"))
    care_follow_up = previous_plant and any(
        word in text
        for word in (
            "water", "sun", "light", "soil", "fertilizer", "price", "cost", "stock", "care", "about it", "this plant",
            "siram", "air", "matahari", "cahaya", "tanah", "pupuk", "harga", "biaya", "stok", "perawatan", "rawat", "tanaman ini",
        )
    )

    if any(greet in text.split() for greet in ("hi", "hello", "hey", "namaste", "halo", "hai", "selamat", "pagi", "siang", "sore", "malam")):
        intent = "greeting"
        reply = (
            "Halo! Saya asisten tanaman pintar Anda. Anda bisa bertanya seperti: "
            "rekomendasi tanaman untuk pemula, tanaman di bawah Rp50.000, cara merawat Snake Plant, mengapa daun menguning, atau bantuan checkout."
        )
        suggestions = SUGGESTION_BANK["start"]

    elif any(word in text for word in ("payment", "razorpay", "upi", "card", "online pay", "cod", "cash", "bayar", "pembayaran", "tunai", "transfer")):
        intent = "payment"
        reply = (
            "Dukungan pembayaran: Metode Bayar di Tempat (COD) langsung aktif pada proyek ini. Pembayaran online Razorpay juga telah siap digunakan "
            "dengan mata uang IDR setelah Anda menambahkan kunci API pada berkas .env lalu memulai ulang server Flask."
        )
        suggestions = ["Cara checkout?", "Lihat keranjang", "Rekomendasi tanaman di bawah Rp100.000", "Pengaturan pembayaran"]

    elif any(word in text for word in ("cart", "checkout", "order", "delivery", "shipping", "address", "keranjang", "pesan", "pesanan", "kirim", "ongkir", "alamat")):
        intent = "order_help"
        reply = (
            "Alur pemesanan: buka halaman Katalog Tanaman, klik Tambah ke Keranjang, periksa jumlah di Keranjang, lalu lanjutkan ke halaman Pembayaran. "
            "Pesanan di atas Rp150.000 mendapatkan gratis ongkos kirim (di bawahnya Rp15.000)."
        )
        suggestions = ["Tanaman untuk pemula", "Metode pembayaran", "Tanaman di bawah Rp100.000", "Cara merawat Snake Plant"]

    elif any(word in text for word in ("disease", "sick", "infection", "yellow", "brown", "spots", "spot", "pest", "wilting", "drooping", "fungal", "leaf problem", "penyakit", "sakit", "infeksi", "kuning", "menguning", "coklat", "cokelat", "bercak", "hama", "layu", "jamur", "masalah daun")):
        intent = "disease"
        reply, suggestions = _disease_reply(raw)
        if plant_mentions:
            context["last_plant_id"] = plant_mentions[0]["id"]

    elif ("compare" in text or " vs " in f" {text} " or " versus " in text or "banding" in text) and len(plant_mentions) >= 2:
        intent = "compare"
        reply = _compare_reply(plant_mentions)
        context["last_plant_id"] = plant_mentions[0]["id"]
        cards = [_plant_card(p) for p in plant_mentions[:2]]
        suggestions = ["Mana yang lebih mudah?", "Lihat tanaman serupa", "Tips perawatan", "Bantuan checkout"]

    elif plant_mentions or care_follow_up:
        intent = "plant_care"
        plant = plant_mentions[0] if plant_mentions else previous_plant
        context["last_plant_id"] = plant["id"]
        reply = _care_reply(plant, raw)
        cards = [_plant_card(plant)]
        suggestions = SUGGESTION_BANK["care"]

    elif any(
        word in text
        for word in (
            "recommend", "suggest", "which", "show", "available", "list", "under", "below", "budget", "beginner",
            "indoor", "outdoor", "flower", "herb", "succulent", "medicinal", "gift", "air",
            "rekomendasi", "rekomendasikan", "saran", "sarankan", "mana", "tampilkan", "tersedia", "daftar",
            "bawah", "kurang", "anggaran", "murah", "pemula", "ruangan", "luar", "bunga", "herbal", "sukulen", "obat", "kado", "hadiah", "udara",
        )
    ):
        intent = "recommendation"
        recommended = _recommend(plants, raw, limit=4)
        cards = [_plant_card(p) for p in recommended]
        if recommended:
            context["last_plant_id"] = recommended[0]["id"]
        budget = _money_limit(raw)
        category = _category_from_message(raw)
        category_labels = {
            "indoor": "tanaman dalam ruangan",
            "outdoor": "tanaman luar ruangan",
            "flowering": "tanaman berbunga",
            "herb": "tanaman herbal",
            "succulent": "tanaman sukulen",
            "medicinal": "tanaman obat",
            "premium": "tanaman koleksi premium",
        }
        intro_bits = []
        if category:
            intro_bits.append(category_labels.get(category, f"kategori {category}"))
        if budget:
            intro_bits.append(f"dengan harga di bawah {_format_rp(budget)}")
        intro = " ".join(intro_bits) if intro_bits else "pilihan tanaman yang cocok untuk Anda"
        names = ", ".join(p["name"] for p in recommended[:4])
        reply = f"Berikut rekomendasi {intro}: {names}. Anda dapat melihat detail atau menambahkannya ke keranjang melalui kartu di bawah."
        suggestions = SUGGESTION_BANK["shop"]

    elif any(word in text for word in ("reminder", "schedule", "notify", "watering time", "pengingat", "jadwal", "ingatkan", "waktu siram")):
        intent = "reminder"
        reply = (
            "Untuk membuat pengingat penyiraman, buka menu Pengingat pada halaman Tips atau alamat /reminders, "
            "lalu masukkan nama tanaman dan tanggal penyiraman agar tersimpan di browser Anda."
        )
        suggestions = ["Penyiraman Snake Plant", "Perawatan Aloe Vera", "Rekomendasi tanaman untuk pemula", "Tips pemupukan"]

    elif any(word in text for word in ("admin", "dashboard", "login", "stock", "add plant", "delete plant", "dasbor", "masuk", "stok", "tambah tanaman", "hapus tanaman")):
        intent = "admin_help"
        reply = (
            "Panel Admin dapat diakses melalui tombol Admin di bilah navigasi atas. Setelah masuk, admin dapat menambah, mengubah, "
            "dan menghapus data tanaman serta memantau pesanan terbaru dan permintaan tanaman."
        )
        suggestions = ["Cara checkout?", "Rekomendasi tanaman untuk pemula", "Metode pembayaran", "Tampilkan tanaman berbunga"]

    else:
        recommended = _recommend(plants, raw, limit=3)
        cards = [_plant_card(p) for p in recommended]
        reply = (
            "Saya dapat membantu pertanyaan seputar perawatan tanaman, gejala penyakit daun, rekomendasi produk, keranjang, dan pembayaran. "
            "Berikut beberapa tanaman yang mungkin sesuai dengan kebutuhan Anda, atau coba tanyakan misalnya: 'rekomendasi tanaman indoor untuk pemula'."
        )
        suggestions = ["Rekomendasi tanaman indoor", "Tanaman hemat air", "Bantuan penyakit daun", "Bantuan checkout"]

    return {
        "reply": reply,
        "speak": reply[:240],
        "intent": intent,
        "suggestions": suggestions,
        "cards": cards,
        "context": context,
    }


def ask(msg: str) -> str:
    return generate_chat_response(msg, [], {})["reply"]
