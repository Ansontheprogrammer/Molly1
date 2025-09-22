import tensorflow as tf

# Function to load and normalize Fashion MNIST
def load_fashion_mnist():
    fashion_mnist = tf.keras.datasets.fashion_mnist
    (train_images, train_labels), (test_images, test_labels) = fashion_mnist.load_data()

    # Normalize pixel values to 0-1
    train_images = train_images / 255.0
    test_images = test_images / 255.0

    return (train_images, train_labels), (test_images, test_labels)

# Optional: function to plot sample images
def plot_samples(train_images, train_labels):
    class_names = ['T-shirt/top', 'Trouser', 'Pullover', 'Dress', 'Coat',
                   'Sandal', 'Shirt', 'Sneaker', 'Bag', 'Ankle boot']

    import matplotlib.pyplot as plt
    plt.figure(figsize=(10,10))
    for i in range(9):
        plt.subplot(3,3,i+1)
        plt.imshow(train_images[i], cmap='gray')
        plt.title(class_names[train_labels[i]])
        plt.axis('off')
    plt.show()
