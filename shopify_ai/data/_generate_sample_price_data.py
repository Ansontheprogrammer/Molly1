import os
import pandas as pd

CSV_PATH = os.path.join(os.path.dirname(__file__), "shopify_products.csv")

def generate_sample_csv(num_samples=100):
    import random
    print("Generating sample price data...")
    os.makedirs("shopify_ai/data", exist_ok=True)

    categories = ["shoes", "shirts", "bags"]
    brands = ["BrandA", "BrandB", "BrandC"]
    colors = ["red", "blue", "green", "black", "white"]
    sizes = ["S", "M", "L", "XL"]
    materials = ["leather", "cotton", "synthetic", "denim"]

    data = []
    for _ in range(num_samples):
        category = random.choice(categories)
        brand = random.choice(brands)
        color = random.choice(colors)
        size = random.choice(sizes)
        material = random.choice(materials)
        base_price = {"shoes": 50, "shirts": 30, "bags": 40}[category]
        price = base_price + random.randint(-5, 20)
        data.append({
            "category": category,
            "brand": brand,
            "color": color,
            "size": size,
            "material": material,
            "price": price
        })

    df = pd.DataFrame(data)
    df.to_csv(CSV_PATH, index=False)
    print(f"Sample CSV generated at {CSV_PATH}")
    return df