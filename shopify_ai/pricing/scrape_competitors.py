# shopify_ai/pricing/scrape_competitors.py

import requests
from bs4 import BeautifulSoup
import pandas as pd
import os
from selenium import webdriver
from selenium.webdriver.chrome.service import Service
from selenium.webdriver.common.by import By
from selenium.webdriver.support.ui import WebDriverWait
from selenium.webdriver.support import expected_conditions as EC
from selenium.webdriver.chrome.options import Options
from webdriver_manager.chrome import ChromeDriverManager
import time
import json
from shopify_ai.pricing.shopify_product_identifer import detect_shopify_products


CSV_PATH = 'shopify_ai/data/shopify_products.csv'

# Competitor sites to scrape
competitor_sites = {
    "OOKIOH": {
        "url": "https://www.ookioh.com/collections/all",
        "selectors": {
            "product": "a[href*='/products/']",
            "name": ".card-information__text",
            "price": ".price__sale .price-item--sale .money, .price__regular .price-item--regular .money"
        }
    },
    "Frankies Bikinis": {
        "url": "https://www.frankiesbikinis.com/collections/all",
        "selectors": {
            "product": ".product-card",
            "name": ".product-card-title",
            "price": ".product-card-price"
        }
    },
    
    # Add more competitors here
}

def init_driver():
    options = Options()
    options.headless = True
    options.add_argument("--disable-gpu")
    options.add_argument("--no-sandbox")
    
    driver = webdriver.Chrome(service=Service(ChromeDriverManager().install()), options=options)
    return driver


def dismiss_popup(driver):
    try:
        # Example: close modal if present
        popup = WebDriverWait(driver, 10).until(
            EC.element_to_be_clickable((By.CSS_SELECTOR, ".needsclick, .klaviyo-close-form"))
        )
        popup.click()
        print("Popup dismissed")
    except:
        pass  # No popup appeared

def scrape_site(url, selectors, driver, competitor_name):
    """
    Scrape a single competitor site for product names and prices.
    Uses Shopify JSON-LD or theme HTML selectors automatically.
    """
    driver.get(url)

    # --- Attempt to close popup ---
    try:
        close_button = WebDriverWait(driver, 10).until(
            EC.element_to_be_clickable((By.CLASS_NAME, "klaviyo-close-form"))
        )
        close_button.click()
        print(f"Popup dismissed on {competitor_name}")
        time.sleep(1)
    except:
        print(f"No popup detected on {competitor_name}")

    # --- Wait for product grid ---
    try:
        WebDriverWait(driver, 15).until(
            EC.presence_of_all_elements_located((By.CSS_SELECTOR, "ul#main-collection-product-grid > li, .product-card, .grid-product"))
        )
    except:
        print(f"Timeout waiting for products on {competitor_name}, continuing anyway.")

    soup = BeautifulSoup(driver.page_source, 'html.parser')
    scraped_data = []

    # --- 1. Try Shopify JSON-LD (most reliable) ---
    for script in soup.find_all("script", type="application/ld+json"):
        try:
            data = json.loads(script.string)
            if isinstance(data, dict) and data.get("@type") == "Product":
                name = data.get("name")
                offers = data.get("offers", {})
                price = offers.get("price")
                if name and price:
                    scraped_data.append({
                        "product_name": name,
                        "competitor": competitor_name,
                        "competitor_price": float(price)
                    })
            elif isinstance(data, list):
                for item in data:
                    if item.get("@type") == "Product":
                        name = item.get("name")
                        offers = item.get("offers", {})
                        price = offers.get("price")
                        if name and price:
                            scraped_data.append({
                                "product_name": name,
                                "competitor": competitor_name,
                                "competitor_price": float(price)
                            })
        except Exception:
            continue

    # --- 2. Fallback: HTML selectors if JSON-LD not found ---
    if not scraped_data:
        products = soup.select(
            "ul#main-collection-product-grid > li, .product-card, .grid-product, .product-item"
        )
        for product in products:
            try:
                name_tag = product.select_one(
                    ".card-information__text, .product-title, .grid-product__title"
                )
                price_tag = product.select_one(
                    ".price .money, .product-card__price, .grid-product__price"
                )
                if name_tag and price_tag:
                    name = name_tag.get_text(strip=True)
                    price_text = price_tag.get_text(strip=True).replace("$", "").replace(",", "")
                    price = float(price_text)
                    scraped_data.append({
                        "product_name": name,
                        "competitor": competitor_name,
                        "competitor_price": price
                    })
            except Exception:
                continue

    return scraped_data


def update_csv(scraped_data):
    """
    Update the shopify_products.csv with scraped competitor prices.
    """
    if os.path.exists(CSV_PATH):
        df = pd.read_csv(CSV_PATH)
    else:
        df = pd.DataFrame(columns=['product_name', 'category', 'base_price', 'competitor', 'competitor_price'])

    for item in scraped_data:
        df = pd.concat([df, pd.DataFrame([{
            'product_name': item['product_name'],
            'category': 'unknown',
            'base_price': 0.0,
            'competitor': item['competitor'],
            'competitor_price': item['competitor_price']
        }])], ignore_index=True)

    df.to_csv(CSV_PATH, index=False)
    print(f"Updated CSV with {len(scraped_data)} competitor prices.")

def get_competitor_prices():
    """
    Scrape all competitors. Falls back to Shopify detection if selectors fail.
    """
    options = Options()
    options.add_argument("--headless=new")
    driver = webdriver.Chrome(options=options)

    competitors = {
        "OOKIOH": {
            "url": "https://ookioh.com/collections/swim",
            "selectors": {
                "items": "div.card-wrapper",
                "product": "a[href*='/products/']",
                "name": "h2.card__heading a",
                "price": "div.price__container span.price-item--regular"
            }
        },
        "Frankies Bikinis": {
            "url": "https://frankiesbikinis.com/collections/swimwear",
            "selectors": {
                "items": "div.card-wrapper",
                "product": "div.ProductItem",
                "name": "h2.ProductItem__Title a",
                "price": "span.ProductItem__Price--highlight"
            }
        },
    }

    print("About to start scrape...")
    all_data = []
    for name, config in competitors.items():
        print(f"\n--- Scraping {name} ---")
        try:
            data = scrape_site(config["url"], config["selectors"], driver, name)
            if data:
                print(f"✅ Scraped {len(data)} products from {name}")
                all_data.extend(data)
            else:
                # fallback to Shopify auto-detect
                print(f"⚠️ No products found with selectors, falling back to Shopify detection for {name}")
                detected = detect_shopify_products(config["url"])
                if detected:
                    print(f"✅ Shopify-detected {len(detected)} products from {name}")
                    all_data.extend(detected)
                else:
                    print(f"❌ Could not detect products for {name}")
        except Exception as e:
            print(f"❌ Error scraping {name}: {e}")

    driver.quit()
    return all_data

# Example run
if __name__ == "__main__":
    prices = get_competitor_prices()
    print("Scraped competitor prices:", prices)
