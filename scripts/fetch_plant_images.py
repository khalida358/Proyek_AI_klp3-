"""
Mengunduh foto tanaman asli (bukan ilustrasi AI) dari Wikipedia / Wikimedia Commons
ke static/images/plants/ dan menyimpan path-nya ke kolom image_url di instance/plants.db.

Aturan keamanan gambar:
1. Tidak menggunakan gambar ilustrasi atau SVG/diagram; hanya foto raster (JPG/PNG/WEBP) yang valid.
2. Pencocokan ketat berdasarkan nama botani / nama umum tanaman; jika tidak ditemukan kecocokan
   yang valid, gambar dilewati (image_url dibiarkan NULL -> fallback ke emoji).
"""

from __future__ import annotations

import json
import os
import re
import sqlite3
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from io import BytesIO
from typing import Optional, Tuple

import pandas as pd
from PIL import Image

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DB_PATH = os.path.join(BASE_DIR, "instance", "plants.db")
CSV_PATH = os.path.join(BASE_DIR, "ai_models", "plant_features.csv")
OUT_DIR = os.path.join(BASE_DIR, "static", "images", "plants")

USER_AGENT = "SmartPlantNursery/1.0 (https://localhost; educational project)"

# Pemetaan akurat untuk 24 tanaman awal + nama umum populer
EXACT_WIKI_TITLES = {
    "areca palm": "Dypsis_lutescens",
    "money plant": "Epipremnum_aureum",
    "snake plant": "Dracaena_trifasciata",
    "peace lily": "Spathiphyllum",
    "aloe vera": "Aloe_vera",
    "tulsi holy basil": "Ocimum_tenuiflorum",
    "jade plant": "Crassula_ovata",
    "rubber plant": "Ficus_elastica",
    "spider plant": "Chlorophytum_comosum",
    "zz plant": "Zamioculcas",
    "lucky bamboo": "Dracaena_sanderiana",
    "monstera deliciosa": "Monstera_deliciosa",
    "bougainvillea": "Bougainvillea",
    "hibiscus": "Hibiscus",
    "rose plant": "Rose",
    "marigold": "Tagetes",
    "curry leaf plant": "Curry_tree",
    "mint plant": "Mentha",
    "lavender": "Lavandula",
    "cactus mix": "Cactus",
    "calathea": "Goeppertia",
    "fern": "Fern",
    "orchid": "Orchid",
    "bonsai ficus": "Ficus_microcarpa",
    "pothos": "Epipremnum_aureum",
    "chinese money plant": "Pilea_peperomioides",
    "cast iron plant": "Aspidistra_elatior",
    "variegated cast iron": "Aspidistra_elatior",
    "bonsai": "Bonsai",
    "fiddle leaf fig": "Ficus_lyrata",
    "swiss cheese plant": "Monstera_adansonii",
    "string of pearls": "Curio_rowleyanus",
    "string of hearts": "Ceropegia_woodii",
    "boston ferns": "Nephrolepis_exaltata",
    "maidenhair ferns": "Adiantum",
    "bird's nest fern": "Asplenium_nidus",
    "staghorn fern": "Platycerium",
    "christmas cactus": "Schlumbergera",
    "easter cactus": "Schlumbergera_gaertneri",
    "thanksgiving cactus": "Schlumbergera_truncata",
    "barrel cactus": "Ferocactus",
    "saguaro cactus": "Saguaro",
    "bunny ears cactus": "Opuntia_microdasys",
    "old lady cactus": "Mammillaria_hahniana",
    "african violets": "Streptocarpus_sect._Saintpaulia",
    "phalaenopsis orchids": "Phalaenopsis",
    "slipper orchid": "Paphiopedilum",
    "tropical hibiscus": "Hibiscus_rosa-sinensis",
    "peace lily sensation": "Spathiphyllum",
    "domino peace lily": "Spathiphyllum",
    "snake plants": "Dracaena_trifasciata",
    "spider plants": "Chlorophytum_comosum",
    "ferns": "Fern",
    "prayer plant": "Maranta_leuconeura",
    "rattlesnake plant": "Goeppertia_insignis",
    "calathea rattlesnake": "Goeppertia_insignis",
    "calathea medallion": "Goeppertia_veitchiana",
    "calathea orbifolia": "Goeppertia_orbifolia",
    "calathea makoyana": "Goeppertia_makoyana",
    "zebra calathea": "Goeppertia_zebrina",
    "pin-stripe calathea": "Goeppertia_ornata",
    "song of india": "Dracaena_reflexa",
    "ming aralia": "Polyscias_fruticosa",
    "false aralia": "Plerandra_elegantissima",
    "polka dot plant": "Hypoestes_phyllostachya",
    "nerve plant": "Fittonia_albivenis",
    "english ivy": "Hedera_helix",
    "wax plant": "Hoya_carnosa",
    "flamingo flower": "Anthurium_andraeanum",
    "anthurium": "Anthurium",
    "adenium": "Adenium_obesum",
    "aeonium": "Aeonium",
    "agave": "Agave",
    "aglaonema": "Aglaonema",
    "haworthia": "Haworthia",
    "echeveria": "Echeveria",
    "kalanchoe": "Kalanchoe",
    "welwitschia": "Welwitschia",
    "buddhist pine": "Podocarpus_macrophyllus",
    "crassulas": "Crassula",
    "cacti": "Cactus",
    "forest cacti": "Epiphytic_cactus",
    "string of turtles": "Peperomia_prostrata",
    "black gem aloe": "Alworthia",
    "echeveria lola": "Echeveria",
    "echeveria perle von nürnberg": "Echeveria",
    "haworthia cooperi": "Haworthia_cooperi",
    "graptoveria": "Graptopetalum",
    "easter lily cactus": "Echinopsis",
    "orchid cactus": "Epiphyllum",
    "chin cactus": "Gymnocalycium",
    "pincushion cactus": "Mammillaria",
    "ball cactus": "Parodia",
    "prickly pear": "Opuntia",
    "rat tail cactus": "Disocactus_flagelliformis",
    "rhipsalis": "Rhipsalis",
    "star cactus": "Astrophytum_asterias",
    "african violets": "Saintpaulia",
    "angel wing begonia": "Begonia",
    "begonia ferox": "Begonia_ferox",
    "polka dot begonia": "Begonia_maculata",
    "rex begonia": "Begonia_rex",
    "aechmea bromeliads": "Aechmea_fasciata",
    "hoya krimson queen": "Hoya_carnosa",
    "hoya mathilde": "Hoya_serpens",
    "shangri la pothos": "Epipremnum_aureum",
    "thai constellation monstera": "Monstera_deliciosa",
}

PLANT_KEYWORDS = (
    "plant", "species", "genus", "flowering", "cultivar", "succulent", "cactus",
    "cacti", "cactaceae", "crassulaceae", "begoniaceae", "bromeliaceae", "gesneriaceae",
    "apocynaceae", "asphodelaceae", "piperaceae", "fern", "palm", "orchid", "ficus",
    "fig", "araceae", "aroid", "monstera", "philodendron", "calathea", "alocasia",
    "aglaonema", "dracaena", "peperomia", "begonia", "hoya", "pothos", "epipremnum",
    "syngonium", "maranta", "anthurium", "sansevieria", "herb", "shrub", "tree",
    "vine", "perennial", "epiphyte", "houseplant", "ornamental", "foliage", "botan",
)


def _http_get_json(url: str) -> Optional[dict]:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except Exception:
        return None


def _is_valid_photo_url(img_url: str) -> bool:
    if not img_url:
        return False
    lower = img_url.lower().split("?")[0]
    if lower.endswith((".svg", ".gif", ".tif", ".tiff")):
        return False
    return any(lower.endswith(ext) for ext in (".jpg", ".jpeg", ".png", ".webp"))


def _fetch_summary_thumb(title_slug: str) -> Optional[str]:
    encoded = urllib.parse.quote(title_slug.replace(" ", "_"), safe="_()-'.")
    url = f"https://en.wikipedia.org/api/rest_v1/page/summary/{encoded}"
    data = _http_get_json(url)
    if not data or data.get("type") == "disambiguation":
        return None
    extract = (data.get("extract", "") + " " + data.get("description", "")).lower()
    if not any(k in extract for k in PLANT_KEYWORDS):
        return None
    thumb = data.get("thumbnail", {}).get("source")
    if thumb and _is_valid_photo_url(thumb):
        # Tingkatkan lebar thumbnail bila memungkinkan
        thumb = re.sub(r"/\d+px-", "/500px-", thumb)
        return thumb
    return None


def _search_wiki_thumb(query_terms: list[str], plant_name: str) -> Optional[str]:
    name_tokens = [t for t in re.split(r"[^a-z0-9]+", plant_name.lower()) if len(t) >= 3]
    for q in query_terms:
        params = urllib.parse.urlencode({
            "action": "query",
            "generator": "search",
            "gsrsearch": q,
            "gsrlimit": "4",
            "prop": "pageimages|extracts",
            "exintro": "1",
            "explaintext": "1",
            "exsentences": "2",
            "piprop": "thumbnail",
            "pithumbsize": "500",
            "format": "json",
        })
        data = _http_get_json(f"https://en.wikipedia.org/w/api.php?{params}")
        pages = (data or {}).get("query", {}).get("pages", {})
        if not pages:
            continue
        sorted_pages = sorted(pages.values(), key=lambda p: p.get("index", 99))
        for page in sorted_pages:
            title = page.get("title", "")
            extract = (page.get("extract", "") + " " + title).lower()
            thumb = page.get("thumbnail", {}).get("source", "")
            if not _is_valid_photo_url(thumb):
                continue
            if not any(k in extract for k in PLANT_KEYWORDS):
                continue
            # Pastikan setidaknya satu token utama nama tanaman muncul di judul atau ringkasan
            if name_tokens and not any(tok in extract for tok in name_tokens):
                continue
            return thumb
    return None


def find_image_url(plant_name: str, csv_slug: Optional[str]) -> Optional[str]:
    nl = plant_name.strip().lower()
    if nl in EXACT_WIKI_TITLES:
        thumb = _fetch_summary_thumb(EXACT_WIKI_TITLES[nl])
        if thumb:
            return thumb

    # Coba judul langsung nama tanaman & nama botani dari slug CSV
    candidates = [plant_name.strip()]
    if csv_slug:
        botanical_guess = csv_slug.replace("-", " ").strip()
        if botanical_guess.lower() != nl:
            candidates.append(botanical_guess)

    for cand in candidates:
        thumb = _fetch_summary_thumb(cand)
        if thumb:
            return thumb

    # Coba pencarian Wikipedia dengan verifikasi kata kunci botani
    search_queries = [f"{plant_name} plant"]
    if csv_slug:
        search_queries.append(csv_slug.replace("-", " "))
    # Fallback ke genus (kata pertama jika cukup spesifik)
    words = [w for w in re.split(r"[^A-Za-z]+", plant_name) if len(w) >= 5]
    if words:
        search_queries.append(f"{words[0]} plant")
    return _search_wiki_thumb(search_queries, plant_name)


def download_and_save(plant_id: int, plant_name: str, csv_slug: Optional[str]) -> Tuple[int, str, Optional[str]]:
    dest_filename = f"plant_{plant_id}.jpg"
    dest_path = os.path.join(OUT_DIR, dest_filename)
    web_path = f"/static/images/plants/{dest_filename}"

    if os.path.exists(dest_path) and os.path.getsize(dest_path) > 1000:
        return plant_id, plant_name, web_path

    img_url = find_image_url(plant_name, csv_slug)
    if not img_url:
        return plant_id, plant_name, None

    try:
        req = urllib.request.Request(img_url, headers={"User-Agent": USER_AGENT})
        with urllib.request.urlopen(req, timeout=12) as resp:
            raw = resp.read()
        img = Image.open(BytesIO(raw)).convert("RGB")
        img.thumbnail((640, 640))
        img.save(dest_path, format="JPEG", quality=85, optimize=True)
        return plant_id, plant_name, web_path
    except Exception:
        if os.path.exists(dest_path):
            os.remove(dest_path)
        return plant_id, plant_name, None


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    df = pd.read_csv(CSV_PATH)
    slug_map = {r["plant_name"].strip().lower(): r["plant_id"].strip() for _, r in df.iterrows()}

    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    plants = cur.execute("SELECT id, name FROM plant WHERE image_url IS NULL ORDER BY id ASC").fetchall()
    if not plants:
        print("Seluruh tanaman sudah memiliki foto.")
        conn.close()
        return

    print(f"Memulai pencarian & pengunduhan foto asli untuk {len(plants)} tanaman...")
    matched = 0
    unmatched = []

    with ThreadPoolExecutor(max_workers=8) as pool:
        futures = {
            pool.submit(download_and_save, pid, pname, slug_map.get(pname.strip().lower())): (pid, pname)
            for pid, pname in plants
        }
        for idx, fut in enumerate(as_completed(futures), 1):
            pid, pname, web_path = fut.result()
            if web_path:
                cur.execute("UPDATE plant SET image_url = ? WHERE id = ?", (web_path, pid))
                matched += 1
            else:
                unmatched.append((pid, pname))
            if idx % 50 == 0 or idx == len(plants):
                print(f"  Progres: {idx}/{len(plants)} (Berhasil: {matched}, Belum ditemukan: {len(unmatched)})")

    conn.commit()
    conn.close()
    print("-" * 60)
    print(f"Selesai! Foto asli tersimpan untuk {matched} dari {len(plants)} tanaman.")
    if unmatched:
        print(f"Tanaman tanpa foto (akan memakai fallback emoji): {len(unmatched)}")
        for pid, pname in unmatched[:20]:
            print(f"  - ID {pid}: {pname}")


if __name__ == "__main__":
    main()
