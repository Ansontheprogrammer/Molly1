from shopify_ai.data.load_dataset import load_fashion_mnist, plot_samples
from shopify_ai.models.cnn_model import create_cnn_model, train_model, predict_classes
import matplotlib.pyplot as plt
from tensorflow.keras.models import load_model
import os

# Paths
MODEL_PATH = 'shopify_ai/models/fashion_mnist_cnn.h5'

# Load dataset
(train_images, train_labels), (test_images, test_labels) = load_fashion_mnist()
plot_samples(train_images, train_labels)

# Check if model already exists
if os.path.exists(MODEL_PATH):
    model = load_model(MODEL_PATH)
    print("Loaded existing model.")
else:
    model = create_cnn_model()
    train_model(model, train_images, train_labels, test_images, test_labels)
    model.save(MODEL_PATH)
    print(f"Model trained and saved to {MODEL_PATH}")

# Generate predictions
predicted_classes = predict_classes(model, test_images)

# Plot first 9 test images with predictions
class_names = ['T-shirt/top', 'Trouser', 'Pullover', 'Dress', 'Coat',
               'Sandal', 'Shirt', 'Sneaker', 'Bag', 'Ankle boot']

plt.figure(figsize=(10,10))
for i in range(9):
    plt.subplot(3,3,i+1)
    plt.imshow(test_images[i], cmap='gray')
    plt.title(f"Pred: {class_names[predicted_classes[i]]}\nActual: {class_names[test_labels[i]]}")
    plt.axis('off')
plt.show()
