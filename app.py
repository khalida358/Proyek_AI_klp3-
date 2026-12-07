import hmac
import hashlib
import json
import os
import uuid
from datetime import datetime
from functools import wraps
from dotenv import load_dotenv
import os

# Load environment variables from .env
load_dotenv()

from flask import Flask, render_template, request, jsonify, redirect, url_for, flash, session
from flask_sqlalchemy import SQLAlchemy
from werkzeug.utils import secure_filename
from sqlalchemy import inspect, text

from ai.disease_model import predict_leaf_disease
from ai.chatbot import generate_chat_response
from ai.plant_recommender import (
    parse_environment_description,
    recommend_plants_with_ann,
    classify_room_image,
)

try:
    import razorpay
except Exception:  # razorpay is optional until keys are added
    razorpay = None

BASE_DIR = os.path.abspath(os.path.dirname(__file__))

app = Flask(__name__)
app.config["SECRET_KEY"] = os.environ.get("SECRET_KEY", "change-this-secret-key-for-production")
app.config["SQLALCHEMY_DATABASE_URI"] = "sqlite:///plants.db"
app.config["SQLALCHEMY_TRACK_MODIFICATIONS"] = False
app.config["UPLOAD_FOLDER"] = os.path.join(BASE_DIR, "uploads")
app.config["MAX_CONTENT_LENGTH"] = 5 * 1024 * 1024

os.makedirs(app.config["UPLOAD_FOLDER"], exist_ok=True)

db = SQLAlchemy(app)

# -------------------------
# Database Models
# -------------------------

class Plant(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    name = db.Column(db.String(120), nullable=False)
    category = db.Column(db.String(80), nullable=False)
    price = db.Column(db.Integer, nullable=False)
    stock = db.Column(db.Integer, nullable=False, default=10)
    sunlight = db.Column(db.String(160), nullable=False)
    water = db.Column(db.String(160), nullable=False)
    soil = db.Column(db.String(160), nullable=False)
    fertilizer = db.Column(db.String(160), nullable=False)
    benefits = db.Column(db.String(400), nullable=False)
    description = db.Column(db.String(700), nullable=False)
    difficulty = db.Column(db.String(40), default="Easy")
    size = db.Column(db.String(60), default="Medium")
    image_emoji = db.Column(db.String(20), default="🌿")
    image_url = db.Column(db.String(500), nullable=True)
    created_at = db.Column(db.DateTime, default=datetime.utcnow)

class Order(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    order_no = db.Column(db.String(50), unique=True, nullable=False)
    customer_name = db.Column(db.String(120), nullable=False)
    email = db.Column(db.String(120), nullable=False)
    phone = db.Column(db.String(30), nullable=False)
    address = db.Column(db.String(500), nullable=False)
    city = db.Column(db.String(80), nullable=False)
    pincode = db.Column(db.String(20), nullable=False)
    items_json = db.Column(db.Text, nullable=False)
    subtotal = db.Column(db.Integer, nullable=False)
    delivery_fee = db.Column(db.Integer, nullable=False, default=0)
    total = db.Column(db.Integer, nullable=False)
    payment_method = db.Column(db.String(50), nullable=False)
    payment_status = db.Column(db.String(50), default="Pending")
    razorpay_order_id = db.Column(db.String(120))
    razorpay_payment_id = db.Column(db.String(120))
    created_at = db.Column(db.DateTime, default=datetime.utcnow)

class PlantRequest(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    name = db.Column(db.String(120), nullable=False)
    phone = db.Column(db.String(30), nullable=False)
    plant_name = db.Column(db.String(120), nullable=False)
    message = db.Column(db.String(600))
    created_at = db.Column(db.DateTime, default=datetime.utcnow)

# -------------------------
# Seed Data
# -------------------------

PLANT_DATA = [
    ("Areca Palm", "Indoor", 49900, 18, "Bright indirect light", "Water when top soil feels dry", "Well-drained loamy soil", "Liquid fertilizer once a month", "Purifies air and adds a tropical look", "A graceful indoor palm suitable for homes, offices and balconies. It improves visual freshness and is beginner friendly.", "Easy", "Medium", "🌴"),
    ("Money Plant", "Indoor", 19900, 35, "Low to bright indirect light", "Water once in 5 to 7 days", "Regular potting mix", "Organic compost monthly", "Popular air-purifying and decorative plant", "Money Plant is one of the easiest indoor plants. It grows well in soil and water and is ideal for desks and living rooms.", "Very Easy", "Small", "🪴"),
    ("Snake Plant", "Indoor", 34900, 28, "Low to bright indirect light", "Water once in 10 to 14 days", "Sandy well-draining soil", "Mild fertilizer every 2 months", "Releases oxygen and needs low maintenance", "A strong architectural plant that survives neglect and is perfect for bedrooms and offices.", "Very Easy", "Medium", "🌵"),
    ("Peace Lily", "Flowering", 44900, 16, "Medium indirect light", "Keep soil slightly moist", "Rich moist potting soil", "Balanced fertilizer monthly", "Elegant white flowers and air purification", "Peace Lily brings a calm elegant look indoors with glossy leaves and white blooms.", "Medium", "Medium", "🌸"),
    ("Aloe Vera", "Medicinal", 24900, 30, "Bright light or morning sun", "Water once in 12 to 15 days", "Cactus or sandy soil", "Very light fertilizer", "Useful gel for skin care and home remedies", "Aloe Vera is a hardy medicinal succulent with thick useful leaves and very low water requirement.", "Very Easy", "Small", "🌱"),
    ("Tulsi Holy Basil", "Medicinal", 9900, 42, "4 to 6 hours sunlight", "Water daily in summer", "Fertile garden soil", "Organic compost every month", "Medicinal, spiritual and aromatic value", "Tulsi is a traditional Indian medicinal plant suitable for balconies and terraces.", "Easy", "Small", "🌿"),
    ("Jade Plant", "Succulent", 29900, 25, "Bright indirect light", "Water once in 10 days", "Fast-draining succulent mix", "Low nitrogen fertilizer", "Symbol of prosperity and easy decor", "A compact succulent with thick glossy leaves. It is perfect for tabletops and sunny windows.", "Easy", "Small", "🪴"),
    ("Rubber Plant", "Indoor", 59900, 14, "Bright indirect light", "Water once a week", "Well-aerated potting mix", "Fertilizer every 4 weeks", "Bold glossy leaves and air purification", "Rubber Plant is a premium indoor foliage plant that gives a stylish modern look to interiors.", "Medium", "Large", "🌳"),
    ("Spider Plant", "Indoor", 29900, 22, "Moderate indirect light", "Water weekly", "Loose potting soil", "Fertilizer twice a month in growing season", "Safe-looking hanging plant with air benefits", "Spider Plant produces baby plantlets and looks beautiful in hanging pots.", "Easy", "Small", "🌿"),
    ("ZZ Plant", "Indoor", 54900, 19, "Low to medium light", "Water every 2 weeks", "Well-draining soil", "Slow-release fertilizer", "Excellent for low-light rooms", "ZZ Plant is a glossy, premium and drought-tolerant plant suitable for beginners.", "Very Easy", "Medium", "🌱"),
    ("Lucky Bamboo", "Indoor", 24900, 40, "Filtered indoor light", "Change water weekly", "Water or pebbles", "Liquid feed once a month", "Feng shui plant for positivity", "Lucky Bamboo is easy to keep in water and makes a neat gift plant.", "Very Easy", "Small", "🎋"),
    ("Monstera Deliciosa", "Indoor", 89900, 10, "Bright indirect light", "Water when top inch is dry", "Peat-based airy soil", "Monthly fertilizer", "Premium decor plant with split leaves", "A statement plant known for large split leaves, ideal for stylish interiors.", "Medium", "Large", "🍃"),
    ("Bougainvillea", "Outdoor", 39900, 18, "Full sunlight", "Water deeply but less often", "Sandy garden soil", "Low nitrogen fertilizer", "Bright colorful outdoor flowering plant", "Bougainvillea is perfect for gardens, terraces and sunny balconies with vibrant flowers.", "Medium", "Large", "🌺"),
    ("Hibiscus", "Flowering", 34900, 20, "Full to partial sun", "Water regularly", "Nutrient-rich garden soil", "Flower booster every month", "Large colorful flowers", "Hibiscus adds bright flowers and is a popular choice for home gardens.", "Medium", "Medium", "🌺"),
    ("Rose Plant", "Flowering", 29900, 24, "5 to 6 hours sunlight", "Water daily in hot weather", "Fertile well-drained soil", "Rose fertilizer monthly", "Classic fragrant flowers", "A beautiful flowering plant for garden beds and balcony pots.", "Medium", "Medium", "🌹"),
    ("Marigold", "Flowering", 8900, 50, "Full sun", "Water moderately", "Garden soil with compost", "Organic compost", "Bright seasonal flowers and pest control", "Marigold is affordable, colorful and useful for gardens and festive decoration.", "Easy", "Small", "🌼"),
    ("Curry Leaf Plant", "Herb", 19900, 32, "Full to partial sunlight", "Water when soil dries", "Fertile garden soil", "Compost monthly", "Fresh leaves for cooking", "A useful kitchen garden plant for Indian homes with aromatic leaves.", "Easy", "Medium", "🌿"),
    ("Mint Plant", "Herb", 7900, 45, "Morning sun or partial shade", "Keep soil moist", "Rich moist soil", "Organic compost", "Fresh herb for drinks and cooking", "Mint grows quickly and is perfect for kitchen gardens and balcony planters.", "Easy", "Small", "🌿"),
    ("Lavender", "Herb", 39900, 15, "Full sun", "Water when dry", "Sandy alkaline soil", "Light fertilizer", "Aromatic and calming fragrance", "Lavender is a fragrant plant suitable for sunny balconies and outdoor pots.", "Medium", "Small", "💜"),
    ("Cactus Mix", "Succulent", 19900, 34, "Bright light", "Water once in 15 to 20 days", "Cactus soil", "Minimal fertilizer", "Low-maintenance decorative plant", "A compact cactus collection for desks and windows. Ideal for low water care.", "Very Easy", "Small", "🌵"),
    ("Calathea", "Indoor", 69900, 12, "Medium indirect light", "Keep evenly moist", "Rich airy soil", "Diluted fertilizer monthly", "Attractive patterned leaves", "Calathea has beautiful leaf patterns and gives a premium indoor aesthetic.", "Medium", "Medium", "🍂"),
    ("Fern", "Indoor", 29900, 21, "Shade or indirect light", "Keep moist", "Moist organic soil", "Light fertilizer", "Soft lush green foliage", "Fern is ideal for shaded corners and gives a fresh forest-like feel.", "Medium", "Small", "🌿"),
    ("Orchid", "Flowering", 99900, 8, "Bright filtered light", "Water weekly", "Orchid bark mix", "Orchid fertilizer", "Premium long-lasting flowers", "Orchid is a premium flowering plant for gifting and elegant indoor decoration.", "Advanced", "Small", "🌷"),
    ("Bonsai Ficus", "Premium", 129900, 7, "Bright indirect light", "Water when top soil dries", "Bonsai soil mix", "Bonsai fertilizer monthly", "Premium decorative miniature tree", "A beautiful bonsai plant that gives a professional and artistic look to any space.", "Medium", "Small", "🌳"),
]

def seed_plants():
    if Plant.query.count() >= 20:
        return
    Plant.query.delete()
    for p in PLANT_DATA:
        plant = Plant(
            name=p[0], category=p[1], price=p[2], stock=p[3], sunlight=p[4], water=p[5], soil=p[6],
            fertilizer=p[7], benefits=p[8], description=p[9], difficulty=p[10], size=p[11], image_emoji=p[12]
        )
        db.session.add(plant)
    db.session.commit()

# -------------------------
# Helpers
# -------------------------

def format_rupiah(value, allow_zero=False):
    """Format angka ke format mata uang Indonesia (Rp dengan pemisah titik)."""
    if value is None or value == "":
        return "Informasi harga belum tersedia"
    try:
        amount = int(value)
    except (TypeError, ValueError):
        return "Informasi harga belum tersedia"
    if not allow_zero and amount <= 0:
        return "Informasi harga belum tersedia"
    return "Rp" + f"{amount:,}".replace(",", ".")


app.jinja_env.filters["rupiah"] = format_rupiah
app.jinja_env.globals["format_rupiah"] = format_rupiah


def admin_required(view):
    @wraps(view)
    def wrapped(*args, **kwargs):
        if not session.get("admin_logged_in"):
            flash("Silakan masuk terlebih dahulu untuk mengakses dasbor admin.", "warning")
            return redirect(url_for("admin_login"))
        return view(*args, **kwargs)
    return wrapped

def get_cart_items_from_request():
    data = request.get_json(silent=True) or request.form
    raw_items = data.get("items", "[]") if hasattr(data, "get") else "[]"
    if isinstance(raw_items, list):
        item_list = raw_items
    else:
        item_list = json.loads(raw_items or "[]")
    clean_items = []
    subtotal = 0
    for item in item_list:
        plant_id = int(item.get("id", 0))
        qty = max(1, int(item.get("quantity", 1)))
        plant = Plant.query.get(plant_id)
        if not plant:
            continue
        qty = min(qty, plant.stock)
        line_total = plant.price * qty
        subtotal += line_total
        clean_items.append({
            "id": plant.id,
            "name": plant.name,
            "price": plant.price,
            "quantity": qty,
            "line_total": line_total,
            "emoji": plant.image_emoji,
            "image_url": plant.image_url or "",
        })
    return clean_items, subtotal

def plant_to_chat_dict(plant):
    return {
        "id": plant.id,
        "name": plant.name,
        "category": plant.category,
        "price": plant.price,
        "stock": plant.stock,
        "sunlight": plant.sunlight,
        "water": plant.water,
        "soil": plant.soil,
        "fertilizer": plant.fertilizer,
        "benefits": plant.benefits,
        "description": plant.description,
        "difficulty": plant.difficulty,
        "size": plant.size,
        "emoji": plant.image_emoji,
        "image_url": plant.image_url or "",
    }


def chatbot_reply(message):
    plants = [plant_to_chat_dict(p) for p in Plant.query.order_by(Plant.name.asc()).all()]
    chat_context = session.get("chat_context", {})
    result = generate_chat_response(message, plants, chat_context)
    session["chat_context"] = result.get("context", {})
    session.modified = True
    return result

# -------------------------
# Public Routes
# -------------------------

@app.route("/")
def home():
    featured = Plant.query.order_by(Plant.id.asc()).limit(8).all()
    categories = [row[0] for row in db.session.query(Plant.category).distinct().all()]
    total_plants = Plant.query.count()
    return render_template("index.html", plants=featured, categories=categories, total_plants=total_plants)

@app.route("/plants")
def plants():
    query = request.args.get("q", "").strip()
    category = request.args.get("category", "").strip()
    sort = request.args.get("sort", "name")
    page = max(1, request.args.get("page", 1, type=int))
    plant_query = Plant.query
    if query:
        plant_query = plant_query.filter(Plant.name.ilike(f"%{query}%") | Plant.benefits.ilike(f"%{query}%") | Plant.category.ilike(f"%{query}%"))
    if category:
        plant_query = plant_query.filter_by(category=category)
    if sort == "low":
        plant_query = plant_query.order_by(Plant.price.asc())
    elif sort == "high":
        plant_query = plant_query.order_by(Plant.price.desc())
    else:
        plant_query = plant_query.order_by(Plant.name.asc())
    pagination = plant_query.paginate(page=page, per_page=24, error_out=False)
    categories = [row[0] for row in db.session.query(Plant.category).distinct().order_by(Plant.category.asc()).all()]
    return render_template(
        "plants.html",
        plants=pagination.items,
        pagination=pagination,
        categories=categories,
        query=query,
        selected_category=category,
        sort=sort,
    )

@app.route("/plant/<int:id>")
def plant_details(id):
    plant = Plant.query.get_or_404(id)
    related = Plant.query.filter(Plant.category == plant.category, Plant.id != plant.id).limit(4).all()
    return render_template("plant_details.html", plant=plant, related=related)

@app.route("/cart")
def cart():
    return render_template("cart.html")
@app.route("/checkout")
def checkout():
    key_id = os.environ.get("RAZORPAY_KEY_ID")
    return render_template("checkout.html", razorpay_key_id=key_id)

@app.route("/care-tips")
def care_tips():
    return render_template("care_tips.html")

@app.route("/disease")
def disease():
    return render_template("disease.html")

@app.route("/rekomendasi")
def rekomendasi():
    return render_template("rekomendasi.html")

@app.route("/reminders")
def reminders():
    return render_template("reminders.html")

@app.route("/request-plant", methods=["GET", "POST"])
def request_plant():
    if request.method == "POST":
        req = PlantRequest(
            name=request.form.get("name", "").strip(),
            phone=request.form.get("phone", "").strip(),
            plant_name=request.form.get("plant_name", "").strip(),
            message=request.form.get("message", "").strip(),
        )
        if not req.name or not req.phone or not req.plant_name:
            flash("Mohon lengkapi nama, nomor telepon, dan nama tanaman.", "danger")
        else:
            db.session.add(req)
            db.session.commit()
            flash("Permintaan tanaman berhasil dikirim. Kami akan segera menghubungi Anda.", "success")
            return redirect(url_for("request_plant"))
    return render_template("request_plant.html")

@app.route("/contact", methods=["GET", "POST"])
def contact():
    if request.method == "POST":
        flash("Terima kasih! Pesan Anda telah kami terima.", "success")
        return redirect(url_for("contact"))
    return render_template("contact.html")

# -------------------------
# API Routes
# -------------------------

@app.route("/api/plants")
def api_plants():
    plants = Plant.query.order_by(Plant.name.asc()).all()
    return jsonify([{
        "id": p.id,
        "name": p.name,
        "category": p.category,
        "price": p.price,
        "stock": p.stock,
        "emoji": p.image_emoji,
        "image_url": p.image_url or "",
        "sunlight": p.sunlight,
        "water": p.water,
        "benefits": p.benefits,
    } for p in plants])

@app.route("/api/cart/summary", methods=["POST"])
def cart_summary():
    items, subtotal = get_cart_items_from_request()
    delivery_fee = 0 if subtotal >= 150000 or subtotal == 0 else 15000
    return jsonify({"items": items, "subtotal": subtotal, "delivery_fee": delivery_fee, "total": subtotal + delivery_fee})

@app.route("/chatbot", methods=["POST"])
def chatbot():
    data = request.get_json(silent=True) or {}
    result = chatbot_reply(data.get("message", ""))
    return jsonify(result)

@app.route("/chatbot/reset", methods=["POST"])
def chatbot_reset():
    session.pop("chat_context", None)
    return jsonify({"success": True, "message": "Riwayat percakapan berhasil dibersihkan."})

@app.route("/api/recommend-environment", methods=["POST"])
def api_recommend_environment():
    data = request.get_json(silent=True) or {}
    description = str(data.get("description", "")).strip()
    location = str(data.get("location", "")).strip()
    overrides = data.get("overrides") if isinstance(data.get("overrides"), dict) else {}

    env = parse_environment_description(description, location=location, overrides=overrides)
    if not env["complete"]:
        field_labels = {
            "lokasi": "Lokasi tanaman (Dalam Rumah atau Halaman)",
            "cahaya": "Kondisi cahaya (redup, sedang, atau sinar matahari langsung)",
            "suhu": "Suhu lingkungan (mis. 28°C atau sejuk/normal/panas)",
            "kelembapan": "Kelembapan udara (mis. 65% atau kering/sedang/lembap)",
        }
        missing_text = ", ".join(field_labels.get(m, m) for m in env["missing_fields"])
        return jsonify({
            "success": False,
            "incomplete": True,
            "extracted": env,
            "missing_fields": env["missing_fields"],
            "message": f"Informasi lingkungan belum lengkap. Mohon lengkapi bagian berikut tanpa ditebak: {missing_text}.",
        })

    plants = [plant_to_chat_dict(p) for p in Plant.query.order_by(Plant.id.asc()).all()]
    result = recommend_plants_with_ann(plants, env, top_k=12)
    for item in result["recommendations"]:
        item["price_formatted"] = format_rupiah(item.get("price"))

    return jsonify({
        "success": True,
        "incomplete": False,
        "extracted": env,
        "recommendations": result["recommendations"],
        "summary_counts": result["summary_counts"],
        "total_evaluated": result["total_evaluated"],
    })

@app.route("/api/classify-room", methods=["POST"])
def api_classify_room():
    file = request.files.get("image")
    if not file or not file.filename:
        return jsonify({"success": False, "message": "Mohon unggah foto ruangan yang jelas."}), 400

    filename = secure_filename(file.filename)
    ext = filename.rsplit(".", 1)[-1].lower() if "." in filename else ""
    if ext not in {"jpg", "jpeg", "png", "webp"}:
        return jsonify({"success": False, "message": "Hanya gambar berformat JPG, JPEG, PNG, atau WEBP yang diperbolehkan."}), 400

    saved_name = f"room_{uuid.uuid4().hex}_{filename}"
    path = os.path.join(app.config["UPLOAD_FOLDER"], saved_name)
    file.save(path)
    try:
        res = classify_room_image(path)
        return jsonify({"success": True, **res})
    except Exception as exc:
        return jsonify({
            "success": False,
            "message": "Gagal mengenali foto ruangan. Pastikan gambar berformat JPG/PNG yang jelas.",
            "error": str(exc),
        }), 500
    finally:
        if os.path.exists(path):
            try:
                os.remove(path)
            except OSError:
                pass

@app.route("/detect", methods=["POST"])
def detect():
    file = request.files.get("image")
    if not file or not file.filename:
        return jsonify({"success": False, "message": "Mohon unggah foto daun tanaman yang jelas."}), 400

    filename = secure_filename(file.filename)
    ext = filename.rsplit(".", 1)[-1].lower() if "." in filename else ""
    if ext not in {"jpg", "jpeg", "png", "webp"}:
        return jsonify({"success": False, "message": "Hanya gambar berformat JPG, JPEG, PNG, atau WEBP yang diperbolehkan."}), 400

    saved_name = f"{uuid.uuid4().hex}_{filename}"
    path = os.path.join(app.config["UPLOAD_FOLDER"], saved_name)
    file.save(path)

    try:
        prediction = predict_leaf_disease(path)
        return jsonify({
            "success": True,
            "disease": prediction["disease"],
            "confidence": prediction["confidence"],
            "advice": prediction["advice"],
            "mode": prediction.get("mode", "Demo analisis gambar"),
            "filename": saved_name,
        })
    except Exception as exc:
        return jsonify({
            "success": False,
            "message": "Gambar tidak dapat dianalisis. Mohon unggah foto daun JPG/PNG yang jelas.",
            "error": str(exc),
        }), 500

@app.route("/api/order", methods=["POST"])
def create_order():
    data = request.get_json(silent=True) or {}
    items, subtotal = get_cart_items_from_request()
    if not items:
        return jsonify({"success": False, "message": "Keranjang belanja masih kosong."}), 400
    required = ["customer_name", "email", "phone", "address", "city", "pincode", "payment_method"]
    missing = [field for field in required if not str(data.get(field, "")).strip()]
    if missing:
        return jsonify({"success": False, "message": "Mohon lengkapi seluruh kolom pengiriman."}), 400
    delivery_fee = 0 if subtotal >= 150000 else 15000
    total = subtotal + delivery_fee
    order = Order(
        order_no="AKS" + datetime.utcnow().strftime("%Y%m%d") + uuid.uuid4().hex[:6].upper(),
        customer_name=data["customer_name"].strip(),
        email=data["email"].strip(),
        phone=data["phone"].strip(),
        address=data["address"].strip(),
        city=data["city"].strip(),
        pincode=data["pincode"].strip(),
        items_json=json.dumps(items),
        subtotal=subtotal,
        delivery_fee=delivery_fee,
        total=total,
        payment_method=data["payment_method"],
        payment_status="Lunas" if data["payment_method"] == "razorpay" and data.get("payment_verified") else "Bayar di Tempat (COD)",
        razorpay_order_id=data.get("razorpay_order_id"),
        razorpay_payment_id=data.get("razorpay_payment_id"),
    )
    db.session.add(order)
    for item in items:
        plant = Plant.query.get(item["id"])
        if plant:
            plant.stock = max(0, plant.stock - item["quantity"])
    db.session.commit()
    return jsonify({"success": True, "order_no": order.order_no, "total": total, "payment_status": order.payment_status})

@app.route("/api/payment/create-razorpay-order", methods=["POST"])
def create_razorpay_order():

    key_id = os.getenv("RAZORPAY_KEY_ID")
    key_secret = os.getenv("RAZORPAY_KEY_SECRET")

    print("KEY ID:", key_id)
    print("KEY SECRET:", key_secret)
    print("Razorpay Module:", razorpay)

    if razorpay is None:
        return jsonify({
            "success": False,
            "message": "Paket Razorpay belum terpasang."
        }), 400

    if not key_id or not key_secret:
        return jsonify({
            "success": False,
            "message": "Kunci API Razorpay belum diatur. Periksa berkas .env Anda."
        }), 400

    items, subtotal = get_cart_items_from_request()

    if not items:
        return jsonify({
            "success": False,
            "message": "Keranjang belanja masih kosong."
        }), 400

    delivery_fee = 0 if subtotal >= 150000 else 15000
    total = subtotal + delivery_fee

    client = razorpay.Client(auth=(key_id, key_secret))

    razor_order = client.order.create({
        "amount": total * 100,
        "currency": "IDR",
        "payment_capture": 1
    })

    session["pending_razorpay_order_id"] = razor_order["id"]

    return jsonify({
        "success": True,
        "key_id": key_id,
        "order_id": razor_order["id"],
        "amount": total * 100,
        "currency": "IDR"
    })
@app.route("/api/payment/verify", methods=["POST"])
def verify_payment():
    data = request.get_json(silent=True) or {}
    secret = os.environ.get("RAZORPAY_KEY_SECRET")
    if not secret:
        return jsonify({"success": False, "message": "Kunci rahasia pembayaran belum dikonfigurasi."}), 400
    order_id = data.get("razorpay_order_id", "")
    payment_id = data.get("razorpay_payment_id", "")
    signature = data.get("razorpay_signature", "")
    if session.get("pending_razorpay_order_id") != order_id:
        return jsonify({"success": False, "message": "Pesanan pembayaran tidak cocok."}), 400
    generated = hmac.new(secret.encode(), f"{order_id}|{payment_id}".encode(), hashlib.sha256).hexdigest()
    if hmac.compare_digest(generated, signature):
        session.pop("pending_razorpay_order_id", None)
        return jsonify({"success": True, "message": "Pembayaran berhasil diverifikasi."})
    return jsonify({"success": False, "message": "Verifikasi pembayaran gagal."}), 400

# -------------------------
# Admin Routes
# -------------------------

@app.route("/admin/login", methods=["GET", "POST"])
def admin_login():
    if request.method == "POST":
        username = request.form.get("username", "")
        password = request.form.get("password", "")
        admin_user = os.environ.get("ADMIN_USERNAME", "admin")
        admin_password = os.environ.get("ADMIN_PASSWORD", "admin123")
        if username == admin_user and password == admin_password:
            session["admin_logged_in"] = True
            flash("Berhasil masuk sebagai admin.", "success")
            return redirect(url_for("admin"))
        flash("Nama pengguna atau kata sandi salah.", "danger")
    return render_template("admin_login.html")

@app.route("/admin/logout")
def admin_logout():
    session.pop("admin_logged_in", None)
    flash("Anda telah keluar dari dasbor admin.", "success")
    return redirect(url_for("home"))

@app.route("/admin")
@admin_required
def admin():
    plants = Plant.query.order_by(Plant.id.desc()).all()
    orders = Order.query.order_by(Order.created_at.desc()).limit(10).all()
    requests = PlantRequest.query.order_by(PlantRequest.created_at.desc()).limit(10).all()
    return render_template("admin.html", plants=plants, orders=orders, requests=requests)

@app.route("/admin/plant/new", methods=["GET", "POST"])
@admin_required
def admin_plant_new():
    return save_plant()

@app.route("/admin/plant/<int:id>/edit", methods=["GET", "POST"])
@admin_required
def admin_plant_edit(id):
    plant = Plant.query.get_or_404(id)
    return save_plant(plant)

def save_plant(plant=None):
    if plant is None:
        plant = Plant()
    if request.method == "POST":
        plant.name = request.form.get("name", "").strip()
        plant.category = request.form.get("category", "").strip() or "Indoor"
        plant.price = int(request.form.get("price") or 0)
        plant.stock = int(request.form.get("stock") or 0)
        plant.sunlight = request.form.get("sunlight", "").strip()
        plant.water = request.form.get("water", "").strip()
        plant.soil = request.form.get("soil", "").strip()
        plant.fertilizer = request.form.get("fertilizer", "").strip()
        plant.benefits = request.form.get("benefits", "").strip()
        plant.description = request.form.get("description", "").strip()
        plant.difficulty = request.form.get("difficulty", "Easy").strip()
        plant.size = request.form.get("size", "Medium").strip()
        plant.image_emoji = request.form.get("image_emoji", "🌿").strip() or "🌿"
        image_url_val = request.form.get("image_url", "").strip()
        plant.image_url = image_url_val or plant.image_url
        if not plant.name or not plant.price:
            flash("Nama dan harga tanaman wajib diisi.", "danger")
        else:
            db.session.add(plant)
            db.session.commit()
            flash("Data tanaman berhasil disimpan.", "success")
            return redirect(url_for("admin"))
    return render_template("admin_plant_form.html", plant=plant)

@app.route("/admin/plant/<int:id>/delete", methods=["POST"])
@admin_required
def admin_plant_delete(id):
    plant = Plant.query.get_or_404(id)
    db.session.delete(plant)
    db.session.commit()
    flash("Tanaman berhasil dihapus.", "success")
    return redirect(url_for("admin"))

# -------------------------
# App Start
# -------------------------

def ensure_database():
    db.create_all()
    inspector = inspect(db.engine)
    columns = {col["name"] for col in inspector.get_columns("plant")} if inspector.has_table("plant") else set()
    required = {"id", "name", "category", "price", "stock", "sunlight", "water", "soil", "fertilizer", "benefits", "description", "difficulty", "size", "image_emoji"}
    if not required.issubset(columns):
        db.drop_all()
        db.create_all()
    elif "image_url" not in columns and inspector.has_table("plant"):
        with db.engine.begin() as conn:
            conn.execute(text("ALTER TABLE plant ADD COLUMN image_url VARCHAR(500)"))
    seed_plants()

with app.app_context():
    ensure_database()

if __name__ == "__main__":
    app.run(debug=True)
