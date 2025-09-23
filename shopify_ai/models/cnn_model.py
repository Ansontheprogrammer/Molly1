"""This model is used for initial training on the FashionMNST dataset"""

from tensorflow.keras import layers, models
import numpy as np

def predict_classes(model, images):
    """
    Generate class predictions from a trained CNN model.

    Parameters
    ----------
    model : keras.Model
        A trained Keras model used for making predictions.
    images : numpy.ndarray
        Input image data, shaped appropriately for the model (e.g., (n_samples, 28, 28)).

    Returns
    -------
    numpy.ndarray
        Array of predicted class indices for each image.
    """
    predictions = model.predict(images)
    predicted_classes = np.argmax(predictions, axis=1)
    return predicted_classes


def create_cnn_model():
    """
    Build and compile a simple Convolutional Neural Network (CNN) for image classification.

    Architecture:
        - Reshape input (28x28) into (28,28,1) for grayscale channel.
        - Conv2D (32 filters, 3x3, ReLU activation)
        - MaxPooling2D (2x2)
        - Conv2D (64 filters, 3x3, ReLU activation)
        - MaxPooling2D (2x2)
        - Flatten
        - Dense (128 units, ReLU activation)
        - Dense (10 units, Softmax activation for multi-class classification)

    Returns
    -------
    keras.Model
        A compiled Keras Sequential CNN model, ready for training.
    """
    model = models.Sequential([
        layers.Reshape((28,28,1), input_shape=(28,28)),
        layers.Conv2D(32, (3,3), activation='relu'),
        layers.MaxPooling2D(2,2),
        layers.Conv2D(64, (3,3), activation='relu'),
        layers.MaxPooling2D(2,2),
        layers.Flatten(),
        layers.Dense(128, activation='relu'),
        layers.Dense(10, activation='softmax')
    ])
    model.compile(optimizer='adam',
                  loss='sparse_categorical_crossentropy',
                  metrics=['accuracy'])
    return model


def train_model(model, train_images, train_labels, test_images, test_labels):
    """
    Train the CNN model on training data and validate on test data.

    Parameters
    ----------
    model : keras.Model
        The compiled Keras model to train.
    train_images : numpy.ndarray
        Training input images (e.g., shape (n_train, 28, 28)).
    train_labels : numpy.ndarray
        Training labels corresponding to train_images.
    test_images : numpy.ndarray
        Validation/test input images.
    test_labels : numpy.ndarray
        Validation/test labels.

    Returns
    -------
    keras.callbacks.History
        A History object containing details about the training process (loss, accuracy, etc.).
    """
    return model.fit(train_images, train_labels,
                     epochs=5,
                     validation_data=(test_images, test_labels))
