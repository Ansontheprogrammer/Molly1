# shopify_ai/data/load_shopify_features.py

import pandas as pd
import os
from sklearn.model_selection import train_test_split
from shopify_ai.data._generate_sample_price_data import generate_sample_csv

CSV_PATH = "shopify_ai/data/shopify_products.csv"

def load_shopify_features():
    if os.getenv("ENV") == "development":
        print("CSV not found, generating a sample CSV...")
        generate_sample_csv()
    df = pd.read_csv(CSV_PATH)

    # One-hot encode categorical features
    X = pd.get_dummies(df.drop("price", axis=1))
    y = df["price"].values

    # split into train and validation
    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)
    return X_train, y_train, X_val, y_val