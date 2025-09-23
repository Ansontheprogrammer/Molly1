import tensorflow as tf
from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split


BASE_DIR = Path(__file__).parent.parent  # points to shopify_ai/
DATASET_DIR = BASE_DIR / "dataset"       # shopify_ai/dataset

def load_shopify_dataset(img_size=(150,150), batch_size=16):
    train_dir = DATASET_DIR / "train"
    val_dir = DATASET_DIR / "validation"

    # Check that directories exist
    if not train_dir.exists() or not val_dir.exists():
        raise FileNotFoundError(f"Could not find dataset directory. Expected at: {DATASET_DIR}")

    train_dataset = tf.keras.preprocessing.image_dataset_from_directory(
        str(train_dir),
        image_size=img_size,
        batch_size=batch_size
    )

    val_dataset = tf.keras.preprocessing.image_dataset_from_directory(
        str(val_dir),
        image_size=img_size,
        batch_size=batch_size
    )

    return train_dataset, val_dataset
