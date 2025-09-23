import os
import requests
from pathlib import Path

# Save inside project (shopify_ai/dataset)
base_dir = Path("shopify_ai/dataset")

IMAGE_URLS = {
    "shoes": [
        "https://images.pexels.com/photos/2529148/pexels-photo-2529148.jpeg",
        "https://images.pexels.com/photos/19090/pexels-photo.jpg",
        "https://images.pexels.com/photos/267202/pexels-photo-267202.jpeg"
    ],
    "bags": [
        "https://images.pexels.com/photos/276517/pexels-photo-276517.jpeg",
        "https://images.pexels.com/photos/322207/pexels-photo-322207.jpeg",
        "https://images.pexels.com/photos/291762/pexels-photo-291762.jpeg"
    ],
    "shirts": [
        "https://images.pexels.com/photos/428338/pexels-photo-428338.jpeg",
        "https://images.pexels.com/photos/2983464/pexels-photo-2983464.jpeg",
        "https://images.pexels.com/photos/1342609/pexels-photo-1342609.jpeg"
    ]
}

def download_images(base_dir, split="train"):
    for category, urls in IMAGE_URLS.items():
        save_dir = base_dir / split / category
        save_dir.mkdir(parents=True, exist_ok=True)

        for i, url in enumerate(urls):
            filename = f"{category}_{i+1}.jpg"
            save_path = save_dir / filename

            if save_path.exists():
                print(f"⚡ Already exists: {save_path}")
                continue

            try:
                response = requests.get(url, timeout=10)
                response.raise_for_status()
                with open(save_path, "wb") as f:
                    f.write(response.content)
                print(f"✅ Saved: {save_path}")
            except Exception as e:
                print(f"❌ Failed to download {url} -> {e}")

if __name__ == "__main__":
    for split in ["train", "validation"]:
        download_images(base_dir, split)
