
from tensorflow.keras.datasets import fashion_mnist

ARTICLES = ["T-shirt","pantalon","pull","robe","manteau","sandale","chemise","chaussure de sport","sac","bottine"]

def load_fashion_mnist():
    (x_train, y_train), (x_test, y_test) = fashion_mnist.load_data()
    return (x_train, y_train), (x_test, y_test)

