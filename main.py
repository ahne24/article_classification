
from tensorflow.keras import backend as K
import matplotlib.pyplot as plt
import seaborn as sns
from src.data_loader import load_fashion_mnist
from src.preprocessing import preprocess_images, one_hot
from src.model import build_model
from src.evaluate import evaluate_model, confusion_mat

def main():
    (x_train, y_train), (x_test, y_test) = load_fashion_mnist()

    channels_first = (K.image_data_format() == "channels_first")
    x_train, x_test, input_shape = preprocess_images(x_train, x_test, channels_first)
    y_train_oh, y_test_oh = one_hot(y_train, y_test)

    print("x_train:", x_train.shape, "x_test:", x_test.shape)
    print("input_shape:", input_shape)

    model = build_model(input_shape)
    model.summary()

    model.fit(
        x_train, y_train_oh,
        epochs=5,
        batch_size=128,
        validation_split=0.1,
        verbose=1
    )

    loss, acc, y_pred, = evaluate_model(model, x_test, y_test_oh, y_test)

    # Matrice de confusion (brute + normalisée)
    confusion_mat(y_test, y_pred, normalize=False)
    confusion_mat(y_test, y_pred, normalize=True)
    


if __name__ == "__main__":
    main()