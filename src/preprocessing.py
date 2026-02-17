import numpy as np
from tensorflow import keras

def preprocess_images(x_train, x_test, channels_first=False):
    # normalisation
    x_train = x_train.astype("float32") / 255.0
    x_test  = x_test.astype("float32") / 255.0

    M, N = x_train.shape[1], x_train.shape[2]

    if channels_first:
        x_train = x_train.reshape(-1, 1, M, N)
        x_test  = x_test.reshape(-1, 1, M, N)
        input_shape = (1, M, N)
    else:
        x_train = x_train.reshape(-1, M, N, 1)
        x_test  = x_test.reshape(-1, M, N, 1)
        input_shape = (M, N, 1)

    return x_train, x_test, input_shape

def one_hot(y_train, y_test, num_classes=10):
    y_train_oh = keras.utils.to_categorical(y_train, num_classes)
    y_test_oh  = keras.utils.to_categorical(y_test, num_classes)
    return y_train_oh, y_test_oh
