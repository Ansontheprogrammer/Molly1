from shopify_ai.data.load_dataset import load_fashion_mnist, plot_samples
from shopify_ai.models.cnn_model import create_cnn_model, train_model

# Load dataset
(train_images, train_labels), (test_images, test_labels) = load_fashion_mnist()

# Optional: plot sample images
plot_samples(train_images, train_labels)

# Create and train the model
model = create_cnn_model()
train_model(model, train_images, train_labels, test_images, test_labels)
