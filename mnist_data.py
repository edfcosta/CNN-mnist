# mnist_data.py
import tensorflow as tf
import numpy as np

IMAGE_SIZE = 28
NUM_CHANNELS = 1
NUM_LABELS = 10
VALIDATION_SIZE = 5000 #mnist tem 70000 amostras

def prepare_MNIST_data():
    (x_train, y_train), (x_test, y_test) = tf.keras.datasets.mnist.load_data()

    # Normalização [0,1]
    x_train = x_train.astype("float32") / 255.0
    x_test  = x_test.astype("float32") / 255.0

    # Expande canal (28,28) → (28,28,1)
    x_train = np.expand_dims(x_train, -1)
    x_test  = np.expand_dims(x_test, -1)

    # Split validação
    x_val = x_train[:VALIDATION_SIZE]
    y_val = y_train[:VALIDATION_SIZE]

    x_train = x_train[VALIDATION_SIZE:]
    y_train = y_train[VALIDATION_SIZE:]

    return x_train, y_train, x_val, y_val, x_test, y_test