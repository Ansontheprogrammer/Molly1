# Shopify AI — README

A small, modular project that builds an AI workflow to help run a Shopify-style business.
It started as a Fashion-MNIST CNN demo (Module 1) and grew into a four-module system that you can run independently or together:

# Module 1 — Fashion MNIST: sample CNN for 28×28 grayscale images (fast experiment / baseline).

# Module 2 — Shopify Image Classifier: train a CNN on product images (train/validation folders).

# Module 3 — Price Predictor: lightweight model that learns price from product features / CSV.

# Module 4 — Competitor Scraper: Selenium/BeautifulSoup scraper (multi-site) that collects competitor product names + prices and writes to CSV.

Quick status (what you already have)

Working Fashion MNIST pipeline (train, predict).

Working small Shopify image classifier (Module 2) that can train on dataset/ folders.

A simple price-predictor scaffolding (Module 3).

A multi-site competitor scraper that successfully scrapes Frankies Bikinis and appends prices to shopify_ai/data/shopify_products.csv. OOKIOH was left for later selector tuning.

Repo layout (important files & folders)
Molly1/ # your root
shopify_ai/
**init**.py
data/
load_dataset.py # Fashion MNIST loader + helpers
load_shopify_dataset.py # image_dataset_from_directory wrapper
load_shopify_price_data.py
\_generate_sample_price_data.py
shopify_products.csv # (created/updated by scraper)
models/
cnn_model.py # Module 1: CNN + train/predict
product_cnn.py # Module 2: Product image CNN
price_predictor.py # Module 3: price model
pricing/
scrape_competitors.py # Module 4: scraper + get_competitor_prices()
shopify_detector.py # auto-detect Shopify products (fallback)
main.py # orchestrator: choose MODULE variable
download_samples.py # helper for creating dataset/ images
dataset/ # optional local product images (train/val)
train/...
validation/...

# Requirements & versions (recommended)

Python: 3.11 recommended (3.10 also fine). TensorFlow historically required specific Python versions; recent TF releases added 3.11 support.
Stack Overflow

TensorFlow: install the pip-recommended stable package for your platform (the official install page is the authoritative guide).
TensorFlow

Selenium (Python bindings): pip install selenium. See Selenium docs for driver/installation details.
Selenium

webdriver-manager (convenience for ChromeDriver): pip install webdriver-manager. Helpful to avoid manual driver downloads.
PyPI

BeautifulSoup: pip install beautifulsoup4.
PyPI

Suggested extra packages:

pip install numpy pandas matplotlib requests beautifulsoup4 selenium webdriver-manager rapidfuzz

Installation (step-by-step)

cd into your project root (e.g., ~/Molly1).

Create & activate a venv:

python -m venv .venv
source .venv/bin/activate # macOS / Linux

# .venv\Scripts\activate # Windows (PowerShell/CMD)

Install core deps:

pip install --upgrade pip
pip install tensorflow numpy pandas matplotlib requests beautifulsoup4 selenium webdriver-manager rapidfuzz

(If TensorFlow install fails on your machine, check the official guide above for CPU/GPU builds and Python compatibility; building from source is rare but possible.)
TensorFlow
+1

Make sure Chrome (or Chromium) is installed if you use the scraper. webdriver-manager will download a matching ChromeDriver when used.

How to run (high level)

Open main.py. At the top there is a MODULE variable:

MODULE = "shopify" # options: "fashion", "shopify", "shopify_price"

fashion → runs Module 1 (Fashion MNIST demo).

shopify → runs Module 2 + Module 4 scraper (image classifier + scrape competitors).

shopify_price → runs Module 2 + Module 4 + Module 3 (runs price-predictor training/prediction).

# Examples:

from project root

python main.py

edit main.py to change MODULE or run copies with env var/args (if you prefer)

Notes:

Module 2 (load_shopify_dataset) expects a dataset/ folder with train/<categories>/ and validation/<categories>/. Use the download_samples.py script or your real images.

Module 4 (scrape_competitors.get_competitor_prices()) needs Chrome and enough permissions; webdriver-manager is used in code to fetch the driver.

What to do with scraped data (practical pipeline)

Store: scraper appends or writes to shopify_ai/data/shopify_products.csv.

Normalize: normalize product names (lowercase, remove punctuation) and currency formatting.

Match: fuzzy-match your product names against competitors (RapidFuzz recommended) to find the best comparable SKU.

Compare: compute difference = our_price - competitor_price and categorize (lower/same/higher) per product.

Act: feed matched products into Module 3 (price predictor) or output a CSV/report for manual decisions.

Limitations & important warnings

Functional limits

Image models are small and designed for experimentation. Not tuned for production accuracy nor for large, high-resolution catalogs.

The price predictor is a simple model scaffold — it depends heavily on feature quality (title/description embedding, categorical features). Expect modest results until you engineer features + more data.

Scraper is robust for many Shopify-style sites but fragile: site HTML changes, popups, anti-bot protections, or site migrations can break selectors. You will need to tune per competitor.

Operational / legal / ethical limits

Respect robots.txt and site Terms of Service. Some sites do not allow scraping or limit what can be collected. Scraping can be legal but may violate a site’s ToS — use responsibly.

Add rate-limiting, random waits, and do not hammer servers. Avoid scraping login-only pages or collecting personal data. If a site explicitly blocks scraping, stop.

Scraping can trigger anti-bot defenses (CAPTCHA, WAF); this code does not bypass those protections and should not be used to attempt to circumvent them.

Price recommendations are advisory only. They don’t account for brand equity, stock, shipping, taxes, returns, or contractual obligations. Use ML outputs as guidance, not final policy.

Suggested workflow for “Are our prices competitive?” (quick guide)

Run get_competitor_prices() to build/refresh shopify_products.csv.

Load your catalog CSV (name + price).

Fuzzy-match (RapidFuzz) each of your products to competitor names. Keep best match and a match score.

Compute relative price metric and mark items as cheaper, on_par, or premium.

Inspect low-score matches manually (non-obvious matches often need human review).

Use this as input to Module 3 (price predictor) to create a data-driven recommendation.

Troubleshooting tips

TensorFlow install errors: check Python version compatibility and use the official install page for platform-specific instructions.
TensorFlow
+1

Selenium errors / ChromeDriver: install webdriver-manager and ensure Chrome is present; see Selenium docs for driver setup.
PyPI
+1

BeautifulSoup: install beautifulsoup4. If pip reports old BeautifulSoup versions, uninstall and reinstall with pip install --upgrade beautifulsoup4.
PyPI

Next steps & improvements (ideas)

Add robust product matching via product-description embeddings (use sentence transformers / CLIP).

Improve scraper: rotate user agents, backoff retries, cache, and store per-site selectors in a config file.

Add a dashboard (Streamlit / FastAPI + React) showing real-time price comparisons and model results.

Improve model training: augment images, tune hyperparameters, add early stopping + model checkpoints, switch to larger architectures or transfer learning for product images.

Limitations recap (short)

Not production-ready: fragile scraping, simple ML models, no auth/rate limiting, no deployment infra.

Pricing recommendations are advisory only and must be reviewed by a human.

Legal/ToS constraints apply to scraping — don’t ignore them.

License

MIT
