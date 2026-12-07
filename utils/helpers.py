def format_price(p):
    if p is None or p == "":
        return "Informasi harga belum tersedia"
    try:
        amount = int(p)
    except (TypeError, ValueError):
        return "Informasi harga belum tersedia"
    if amount <= 0:
        return "Informasi harga belum tersedia"
    return "Rp" + f"{amount:,}".replace(",", ".")
