
from tensorflow import keras
from tensorflow.keras import layers

def build_model(input_shape, num_classes=10):
    model = keras.Sequential([
        layers.Conv2D(16, 3, padding="same", activation="relu", input_shape=input_shape),
        layers.MaxPooling2D(2),
        layers.Flatten(),
        layers.Dense(128, activation="relu"),
        layers.Dense(num_classes, activation="softmax")
    ])

    model.compile(optimizer="adam", loss="categorical_crossentropy", metrics=["accuracy"])
    return model
