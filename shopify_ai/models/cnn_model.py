from tensorflow.keras import layers, models
import numpy as np

def predict_classes(model, images):
    predictions = model.predict(images)
    predicted_classes = np.argmax(predictions, axis=1)
    return predicted_classes

def create_cnn_model():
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
    model.fit(train_images, train_labels,
              epochs=5,
              validation_data=(test_images, test_labels))
