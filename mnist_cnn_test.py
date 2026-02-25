# mnist_cnn_test.py
import tensorflow as tf
import mnist_data

MODEL_PATH = "model/mnist_cnn3.h5"

def test():
    _, _, _, _, x_test, y_test = mnist_data.prepare_MNIST_data()

    model = tf.keras.models.load_model(MODEL_PATH)

    loss, acc = model.evaluate(x_test, y_test)
    print(f"Test accuracy: {acc:.4f}")

if __name__ == "__main__":
    test()