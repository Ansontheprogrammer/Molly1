import requests
from bs4 import BeautifulSoup
import json

def detect_shopify_products(url):
    """
    Automatically detect Shopify products on a webpage.
    Returns a list of {name, price, currency}.
    """

    response = requests.get(url, headers={"User-Agent": "Mozilla/5.0"})
    soup = BeautifulSoup(response.text, "html.parser")

    products = []

    # --- 1. Look for JSON-LD structured product data ---
    for script in soup.find_all("script", type="application/ld+json"):
        try:
            data = json.loads(script.string)
            if isinstance(data, dict) and data.get("@type") == "Product":
                products.append({
                    "name": data.get("name"),
                    "price": data.get("offers", {}).get("price"),
                    "currency": data.get("offers", {}).get("priceCurrency"),
                })
            elif isinstance(data, list):
                for item in data:
                    if item.get("@type") == "Product":
                        products.append({
                            "name": item.get("name"),
                            "price": item.get("offers", {}).get("price"),
                            "currency": item.get("offers", {}).get("priceCurrency"),
                        })
        except Exception:
            continue

    # --- 2. Look for Shopify product cards (common selectors) ---
    for card in soup.select(".product-card, .grid-product, .product-item, .card-information"):
        name = None
        price = None

        name_el = card.select_one(
            ".product-card-title, .grid-product__title, .product-title, .card-information__text"
        )
        price_el = card.select_one(
            ".product-card-price, .grid-product__price, .price-item, .money"
        )

        if name_el:
            name = name_el.get_text(strip=True)
        if price_el:
            price = price_el.get_text(strip=True)

        if name and price:
            products.append({"name": name, "price": price, "currency": None})

    return products
