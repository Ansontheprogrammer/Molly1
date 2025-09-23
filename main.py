import os
import matplotlib.pyplot as plt
from tensorflow.keras.models import load_model

# Module 1 (Fashion MNIST)
from shopify_ai.data.load_dataset import load_fashion_mnist, plot_samples
from shopify_ai.models.cnn_model import create_cnn_model, train_model, predict_classes
# Module 2 (Shopify dataset)
from shopify_ai.data.load_shopify_dataset import load_shopify_dataset
from shopify_ai.data.load_shopify_price_data import load_shopify_features
from shopify_ai.models.product_cnn import create_product_cnn, train_product_cnn, predict_classes as predict_products

# Module 3 (Price Predictor)
from shopify_ai.models.price_predictor import create_price_model, train_price_model

# Module 4: Competitor Pricing Scraper
from shopify_ai.pricing.scrape_competitors import get_competitor_prices

MODULE = "shopify"  # options: "fashion", "shopify", "shopify_price"

# ---------- Module 1: Fashion MNIST ----------
if MODULE == "fashion":
    MODEL_PATH = 'shopify_ai/models/fashion_mnist_cnn.h5'
    (train_images, train_labels), (test_images, test_labels) = load_fashion_mnist()
    plot_samples(train_images, train_labels)

    if os.path.exists(MODEL_PATH):
        model = load_model(MODEL_PATH)
        print("Loaded existing Fashion MNIST model.")
    else:
        model = create_cnn_model()
        train_model(model, train_images, train_labels, test_images, test_labels)
        model.save(MODEL_PATH)
        print(f"Model trained and saved to {MODEL_PATH}")

    predicted_classes = predict_classes(model, test_images)
    class_names = ['T-shirt/top', 'Trouser', 'Pullover', 'Dress', 'Coat',
                   'Sandal', 'Shirt', 'Sneaker', 'Bag', 'Ankle boot']

    plt.figure(figsize=(10,10))
    for i in range(9):
        plt.subplot(3,3,i+1)
        plt.imshow(test_images[i], cmap='gray')
        plt.title(f"Pred: {class_names[predicted_classes[i]]}\nActual: {class_names[test_labels[i]]}")
        plt.axis('off')
    plt.show()


# ---------- Module 2: Shopify Image CNN ----------
elif MODULE in ["shopify", "shopify_price"]:
    MODEL_PATH = 'shopify_ai/models/shopify_cnn.h5'
    train_ds, val_ds = load_shopify_dataset()
    print("Train batches:", len(train_ds))
    print("Validation batches:", len(val_ds))

    if os.path.exists(MODEL_PATH):
        model = load_model(MODEL_PATH)
        print("Loaded existing Shopify CNN model.")
    else:
        model = create_product_cnn(input_shape=(150,150,3), num_classes=3)
        train_product_cnn(model, train_ds, val_ds)
        model.save(MODEL_PATH)
        print(f"Model trained and saved to {MODEL_PATH}")

    predictions = predict_products(model, val_ds)
    print("Predictions on validation set:", predictions[:10])

    # ---------------- Module 4: Scrape competitor prices ----------------
    competitor_prices = get_competitor_prices()
    print("Live competitor pricing data:", competitor_prices)
    print("Predictions on validation set:", predictions[:10])

    # ---------- Module 3: Price Predictor ----------
    if MODULE == "shopify_price":
        print("Loading shopify price...")
        PRICE_MODEL_PATH = 'shopify_ai/models/price_predictor.h5'
        X_train, y_train, X_val, y_val = load_shopify_features()

        if os.path.exists(PRICE_MODEL_PATH):
            price_model = load_model(PRICE_MODEL_PATH)
            print("Loaded existing price predictor model.")
        else:
            input_dim = X_train.shape[1]
            price_model = create_price_model(input_dim)
            train_price_model(price_model, X_train, y_train, X_val, y_val)
            price_model.save(PRICE_MODEL_PATH)
            print(f"Price predictor model trained and saved to {PRICE_MODEL_PATH}")

        sample_X = X_val[:5]
        predicted_prices = price_model.predict(sample_X)
        
        print("Predicted prices for sample products:", predicted_prices.flatten())
