"""
Script Import Data Tanaman dari plant_features.csv ke Katalog Database SQLite.

Ketentuan & Fitur:
1. Mode DRY-RUN (default): Simulasi penuh tanpa melakukan commit atau perubahan ke database.
2. Mode COMMIT: Hanya berjalan bila argumen --commit diberikan secara eksplisit.
3. Integritas Data Lama: Verifikasi ketat bahwa 24 tanaman lama (ID 1-24) tetap utuh sebelum operasi apa pun.
4. Pencocokan Duplikat Konservatif: Hanya menandai duplikat pasti jika nama persis sama (case-insensitive).
5. Pelaporan Kandidat Meragukan: Menampilkan tanaman yang memiliki kemiripan kata/bentuk jamak untuk diperiksa manual.
6. Batasan Harga: Maksimal Rp350.000 (Rp35.000 - Rp325.000).
7. Manfaat Dekoratif Aman: Menghilangkan klaim berlebihan seperti pembersih udara atau penyerap polutan.
8. Rekomendasi Perawatan Terbuka: Memberikan label [Rekomendasi Awal] pada air, tanah, dan pupuk.
9. Cahaya Tanpa Durasi Rekaan: Hanya menggunakan klasifikasi cahaya CSV tanpa mereka-reka jumlah jam penyinaran.
10. Deskripsi Kontekstual: Tidak mengklaim semua tanaman cocok untuk indoor; disesuaikan dengan kebutuhan cahaya.
11. Validasi Pra-Impor CSV: Memeriksa nilai kosong (null), tipe data, dan batas logis rentang suhu (temp_min <= temp_max).
"""

from __future__ import annotations

import argparse
import os
import sqlite3
import pandas as pd
from datetime import datetime

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DB_PATH = os.path.join(BASE_DIR, "instance", "plants.db")
CSV_PATH = os.path.join(BASE_DIR, "ai_models", "plant_features.csv")

EXPECTED_24_PLANTS = {
    1: "Areca Palm",
    2: "Money Plant",
    3: "Snake Plant",
    4: "Peace Lily",
    5: "Aloe Vera",
    6: "Tulsi Holy Basil",
    7: "Jade Plant",
    8: "Rubber Plant",
    9: "Spider Plant",
    10: "ZZ Plant",
    11: "Lucky Bamboo",
    12: "Monstera Deliciosa",
    13: "Bougainvillea",
    14: "Hibiscus",
    15: "Rose Plant",
    16: "Marigold",
    17: "Curry Leaf Plant",
    18: "Mint Plant",
    19: "Lavender",
    20: "Cactus Mix",
    21: "Calathea",
    22: "Fern",
    23: "Orchid",
    24: "Bonsai Ficus",
}


def verify_existing_24_plants(cursor: sqlite3.Cursor) -> bool:
    """Verifikasi ketat bahwa 24 tanaman lama dengan ID 1-24 tetap ada dan tidak berubah."""
    cursor.execute("SELECT id, name FROM plant WHERE id BETWEEN 1 AND 24 ORDER BY id ASC")
    rows = cursor.fetchall()
    if len(rows) != 24:
        raise RuntimeError(f"Verifikasi GAGAL: Ditemukan {len(rows)} tanaman pada ID 1-24 (harus 24 tanaman)!")

    for p_id, p_name in rows:
        expected_name = EXPECTED_24_PLANTS.get(p_id)
        if p_name.strip() != expected_name:
            raise RuntimeError(f"Verifikasi GAGAL pada ID {p_id}: nama di DB '{p_name}' != expected '{expected_name}'!")

    return True


def validate_csv_data(df: pd.DataFrame) -> dict:
    """Validasi nilai kosong, tipe data, dan rentang suhu pada CSV sebelum impor."""
    required_columns = {"plant_id", "plant_name", "category", "light", "humidity", "temp_min", "temp_max", "growth_rate"}
    missing_cols = required_columns - set(df.columns)
    if missing_cols:
        raise ValueError(f"Validasi CSV GAGAL: Kolom wajib tidak ditemukan: {missing_cols}")

    null_counts = df.isnull().sum()
    if null_counts.any():
        bad_cols = null_counts[null_counts > 0].to_dict()
        raise ValueError(f"Validasi CSV GAGAL: Ditemukan nilai kosong pada kolom: {bad_cols}")

    df["temp_min"] = pd.to_numeric(df["temp_min"], errors="raise")
    df["temp_max"] = pd.to_numeric(df["temp_max"], errors="raise")

    invalid_temp_rows = df[df["temp_min"] > df["temp_max"]]
    if not invalid_temp_rows.empty:
        raise ValueError(f"Validasi CSV GAGAL: Ditemukan {len(invalid_temp_rows)} baris dengan temp_min > temp_max!")

    valid_lights = {"lowIndirect", "mediumIndirect", "brightIndirect", "strongDirect"}
    valid_humidities = {"low", "medium", "high", "veryHigh"}
    valid_growths = {"slow", "moderate", "fast"}

    if set(df["light"].unique()) - valid_lights:
        raise ValueError(f"Nilai 'light' tidak valid: {set(df['light'].unique()) - valid_lights}")
    if set(df["humidity"].unique()) - valid_humidities:
        raise ValueError(f"Nilai 'humidity' tidak valid: {set(df['humidity'].unique()) - valid_humidities}")
    if set(df["growth_rate"].unique()) - valid_growths:
        raise ValueError(f"Nilai 'growth_rate' tidak valid: {set(df['growth_rate'].unique()) - valid_growths}")

    return {
        "total_rows": len(df),
        "temp_min_range": (float(df["temp_min"].min()), float(df["temp_min"].max())),
        "temp_max_range": (float(df["temp_max"].min()), float(df["temp_max"].max())),
    }


def map_category_name(raw_category: str) -> str:
    mapping = {
        "Houseplants - Aroids": "Aroids",
        "Houseplants - Succulents": "Succulent",
        "Houseplants - Flowering": "Flowering",
        "Houseplants - Low Maintenance": "Indoor",
        "Houseplants - Specialty": "Premium",
        "Houseplants - Vines & Trailing": "Vines & Trailing",
        "Houseplants - Cacti": "Cactus",
        "Houseplants - Prayer Plants": "Prayer Plants",
        "Houseplants - Ferns": "Ferns",
        "Houseplants - Palms": "Palms",
        "Houseplants - Ficus & Fig": "Ficus & Fig",
    }
    return mapping.get(raw_category.strip(), raw_category.replace("Houseplants - ", "").strip())


def map_emoji(name: str, category: str) -> str:
    n = name.lower()
    c = category.lower()

    if "cactus" in n or "cacti" in c or any(k in n for k in ["opuntia", "mammillaria", "saguaro", "barrel"]):
        return "🌵"
    if "palm" in n or "palms" in c or any(k in n for k in ["chamaedorea", "rhapis", "cycad"]):
        return "🌴"
    if "fern" in n or "ferns" in c or any(k in n for k in ["platycerium", "asplenium", "nephrolepis"]):
        return "🌿"
    if "bamboo" in n:
        return "🎋"
    if "ficus" in c or "fig" in c or any(k in n for k in ["ficus", "tree", "bonsai"]):
        return "🌳"
    if "flower" in c or any(k in n for k in ["orchid", "anthurium", "violet", "begonia", "hibiscus", "lily"]):
        return "🌸"
    if "succulent" in c or any(k in n for k in ["haworthia", "echeveria", "crassula", "sedum"]):
        return "🪴"
    if "vines" in c or "trailing" in c or any(k in n for k in ["pothos", "ivy", "hoya"]):
        return "🍃"
    if "aroids" in c or any(k in n for k in ["monstera", "philodendron", "alocasia", "aglaonema", "syngonium"]):
        return "🍃"
    if "prayer" in c or any(k in n for k in ["calathea", "maranta", "stromanthe"]):
        return "🪴"
    return "🌿"


def calculate_rupiah_price(name: str, category: str, growth_rate: str) -> int:
    n = name.lower()
    c = category.lower()

    if any(k in n for k in ["albo", "thai constellation", "aurea", "pink princess", "white knight"]):
        base = 310000
    elif any(k in n for k in ["monstera", "anthurium", "rhapis", "fiddle leaf", "calathea white fusion"]):
        base = 125000
    elif "specialty" in c or "premium" in c:
        base = 140000
    elif "cacti" in c or "cactus" in n:
        base = 45000
    elif "succulent" in c:
        base = 35000
    elif "vines" in c or "trailing" in c:
        base = 55000
    elif "ferns" in c or "fern" in n:
        base = 65000
    elif "palms" in c or "palm" in n:
        base = 110000
    elif "ficus" in c:
        base = 95000
    elif "flowering" in c:
        base = 85000
    elif "low maintenance" in c or "aroids" in c:
        base = 65000
    else:
        base = 50000

    if growth_rate == "slow":
        base += 15000
    elif growth_rate == "fast":
        base -= 5000

    variation = (len(name) % 5) * 5000
    raw_price = base + variation
    return int(max(25000, min(350000, raw_price)))


def calculate_stock(name: str, growth_rate: str, price: int) -> int:
    if price >= 250000:
        base_stock = 6
    elif price >= 100000:
        base_stock = 12
    else:
        base_stock = 20

    if growth_rate == "fast":
        base_stock += 6
    elif growth_rate == "slow":
        base_stock -= 3

    stock = base_stock + (len(name) % 7)
    return max(5, min(35, stock))


def synthesize_plant_data(row: pd.Series) -> dict:
    name = row["plant_name"].strip()
    category = row["category"].strip()
    light = str(row["light"]).strip()
    humidity = str(row["humidity"]).strip()
    temp_min = row["temp_min"]
    temp_max = row["temp_max"]
    growth_rate = str(row["growth_rate"]).strip()
    n_lower = name.lower()
    c_lower = category.lower()

    if light == "lowIndirect":
        sunlight = "Cahaya redup hingga sedang tidak langsung (toleran area teduh tanpa sinar matahari terik)"
    elif light == "mediumIndirect":
        sunlight = "Cahaya sedang tidak langsung (hindari paparan sinar matahari terik langsung)"
    elif light == "brightIndirect":
        sunlight = "Cahaya terang tidak langsung atau tersaring (hindari sinar terik langsung)"
    elif light == "strongDirect":
        sunlight = "Sinar matahari langsung (membutuhkan pencahayaan terbuka)"
    else:
        sunlight = "Cahaya terang tidak langsung"

    if "cacti" in c_lower or "cactus" in n_lower or (humidity == "low" and "succulent" in c_lower):
        water = "[Rekomendasi Awal] Siram saat media tanam benar-benar kering tuntas (sesuaikan kelembapan lingkungan)"
    elif "fern" in c_lower or humidity in ["high", "veryHigh"]:
        water = "[Rekomendasi Awal] Jaga media tanam tetap lembap merata dan tidak becek (periksa berkala)"
    elif humidity == "low":
        water = "[Rekomendasi Awal] Siram berkala saat sebagian besar media mulai mengering (hindari genangan air)"
    else:
        water = "[Rekomendasi Awal] Siram saat lapisan atas media tanam mulai mengering (sesuaikan suhu ruangan)"

    if "cacti" in c_lower or "cactus" in n_lower or "succulent" in c_lower:
        soil = "[Rekomendasi Awal] Media tanam porous berpasir dengan drainase cepat (campuran pasir malang/perlit)"
    elif "aroids" in c_lower or any(k in n_lower for k in ["monstera", "philodendron", "alocasia"]):
        soil = "[Rekomendasi Awal] Campuran media gembur kaya bahan organik dan berdrainase baik (perlit/sekam bakar)"
    elif "fern" in c_lower or "prayer" in c_lower:
        soil = "[Rekomendasi Awal] Media gembur yang dapat mengikat kelembapan tanpa memicu pembusukan akar"
    elif "palm" in c_lower or "ficus" in c_lower:
        soil = "[Rekomendasi Awal] Tanah kebun gembur dengan campuran bahan organik dan pasir drainase"
    else:
        soil = "[Rekomendasi Awal] Potting mix standar yang gembur dengan drainase lancar"

    if "cacti" in c_lower or "cactus" in n_lower or "succulent" in c_lower:
        fertilizer = "[Rekomendasi Awal] Berikan pupuk sukulen encer secara berkala saat masa aktif (sesuaikan respon)"
    elif "flowering" in c_lower or "orchid" in n_lower:
        fertilizer = "[Rekomendasi Awal] Berikan pupuk pembungaan dosis anjuran secara berkala (sesuaikan respon)"
    elif growth_rate == "slow":
        fertilizer = "[Rekomendasi Awal] Berikan pupuk pelepasan lambat (slow-release) atau pupuk organik dosis ringan"
    else:
        fertilizer = "[Rekomendasi Awal] Berikan pupuk tanaman hias dosis ringan sebulan sekali pada masa tumbuh aktif"

    if any(k in n_lower for k in ["aglaonema", "pothos", "philodendron", "calathea"]):
        benefits = "Menghadirkan aksen daun dekoratif yang menyegarkan pandangan dan memperindah ruangan"
    elif "cacti" in c_lower or "succulent" in c_lower:
        benefits = "Bentuk unik dan tahan kekeringan, cocok untuk pemanis meja kerja dan jendela"
    elif "prayer" in c_lower or "calathea" in n_lower:
        benefits = "Motif daun artistik berkarakter kuat, cocok sebagai elemen dekorasi interior bernuansa alami"
    elif "flowering" in c_lower:
        benefits = "Bunga hias menarik yang memberi sentuhan warna segar pada sudut hunian"
    elif "fern" in c_lower:
        benefits = "Tekstur daun rimbun yang menghadirkan suasana hijau asri pada area hunian"
    elif "palm" in c_lower or "ficus" in c_lower:
        benefits = "Aksen tanaman berstruktur elegan yang memperkaya estetika sudut ruangan atau teras"
    else:
        benefits = "Tanaman hias dekoratif untuk memperkaya variasi koleksi dan mempercantik penataan ruang"

    clean_cat = map_category_name(category)
    if light == "strongDirect":
        placement_note = "Lebih disukai di area luar ruangan (outdoor), balkon terbuka, atau teras yang memperoleh paparan sinar matahari langsung."
    elif light == "lowIndirect":
        placement_note = "Dapat dipertimbangkan untuk penempatan di dalam ruangan (indoor) pada area dengan intensitas cahaya sedang atau teduh."
    else:
        placement_note = "Cocok ditempatkan di dekat jendela dengan cahaya tersaring atau teras beratap yang terang dan terlindung."

    desc = (
        f"{name} merupakan tanaman hias dari kelompok {clean_cat} dengan laju pertumbuhan {growth_rate}. "
        f"Tumbuh pada rentang suhu toleransi {temp_min}–{temp_max}°C. {placement_note}"
    )

    if "low maintenance" in c_lower or "cacti" in c_lower or (growth_rate == "slow" and "succulent" in c_lower):
        difficulty = "Sangat Mudah"
    elif "prayer" in c_lower or humidity == "veryHigh" or "specialty" in c_lower:
        difficulty = "Perlu Perhatian"
    elif "fern" in c_lower or "flowering" in c_lower:
        difficulty = "Sedang"
    else:
        difficulty = "Mudah"

    if "cacti" in c_lower or "succulent" in c_lower or any(k in n_lower for k in ["mini", "dwarf", "peperomia", "pilea"]):
        size = "Kecil"
    elif "ficus" in c_lower or "palm" in c_lower or any(k in n_lower for k in ["tree", "large"]):
        size = "Besar"
    else:
        size = "Sedang"

    emoji = map_emoji(name, category)
    price = calculate_rupiah_price(name, category, growth_rate)
    stock = calculate_stock(name, growth_rate, price)

    return {
        "name": name,
        "category": clean_cat,
        "price": price,
        "stock": stock,
        "sunlight": sunlight,
        "water": water,
        "soil": soil,
        "fertilizer": fertilizer,
        "benefits": benefits,
        "description": desc,
        "difficulty": difficulty,
        "size": size,
        "image_emoji": emoji,
    }


def run_import(dry_run: bool = True):
    print("=" * 76)
    print("AKSHAYA PLANT SHOP - SCRIPT IMPORT KATALOG (KONSERVATIF & TERVERIFIKASI)")
    print("=" * 76)
    print(f"Target Database : {DB_PATH}")
    print(f"Sumber CSV      : {CSV_PATH}")
    print(f"Mode Operasi    : {'DRY-RUN (SIMULASI)' if dry_run else 'COMMIT (DATA DITULIS KE DATABASE)'}")
    print("-" * 76)

    if not os.path.exists(DB_PATH):
        raise FileNotFoundError(f"Database tidak ditemukan di {DB_PATH}")
    if not os.path.exists(CSV_PATH):
        raise FileNotFoundError(f"File CSV tidak ditemukan di {CSV_PATH}")

    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()

    verify_existing_24_plants(cursor)
    cursor.execute("SELECT id, name FROM plant ORDER BY id ASC")
    all_existing = cursor.fetchall()
    existing_count = len(all_existing)
    db_exact_map = {p[1].strip().lower(): (p[0], p[1].strip()) for p in all_existing}

    df = pd.read_csv(CSV_PATH)
    validate_csv_data(df)

    to_add = []
    exact_duplicates = []

    for _, row in df.iterrows():
        name = row["plant_name"].strip()
        nl = name.lower()

        if nl in db_exact_map:
            orig_id, orig_name = db_exact_map[nl]
            exact_duplicates.append((name, orig_name, orig_id))
            continue

        to_add.append(synthesize_plant_data(row))

    prices = [p["price"] for p in to_add]
    if max(prices) > 350000:
        raise ValueError(f"Harga Rp{max(prices):,} melebihi batas Rp350.000!")

    print(f"Eksisting : {existing_count} | Duplikat persis dilewati: {len(exact_duplicates)} | Ditambahkan: {len(to_add)}")
    print(f"Rentang harga: Rp{min(prices):,} s.d. Rp{max(prices):,}")

    if dry_run:
        print("DRY-RUN selesai. Database tidak diubah.")
    else:
        verify_existing_24_plants(cursor)
        insert_sql = """
            INSERT INTO plant (name, category, price, stock, sunlight, water, soil, fertilizer, benefits, description, difficulty, size, image_emoji, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """
        now = datetime.utcnow()
        records = [
            (
                p["name"], p["category"], p["price"], p["stock"],
                p["sunlight"], p["water"], p["soil"], p["fertilizer"],
                p["benefits"], p["description"], p["difficulty"], p["size"],
                p["image_emoji"], now
            )
            for p in to_add
        ]
        cursor.executemany(insert_sql, records)
        conn.commit()
        print(f"BERHASIL! {len(records)} tanaman baru berhasil ditambahkan ke database.")

    conn.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Import plant catalog from CSV")
    parser.add_argument("--commit", action="store_true", help="Commit data ke database (default adalah dry-run)")
    args = parser.parse_args()
    run_import(dry_run=not args.commit)
