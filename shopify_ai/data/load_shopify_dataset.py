import os
import tensorflow as tf

def load_shopify_dataset(base_dir="dataset", img_size=(150, 150), batch_size=32):
    train_dir = os.path.join(base_dir, "train")
    val_dir = os.path.join(base_dir, "validation")
    
    train_dataset = tf.keras.preprocessing.image_dataset_from_directory(
        train_dir,
        image_size=img_size,
        batch_size=batch_size
    )
    
    val_dataset = tf.keras.preprocessing.image_dataset_from_directory(
        val_dir,
        image_size=img_size,
        batch_size=batch_size
    )
    
    return train_dataset, val_dataset
