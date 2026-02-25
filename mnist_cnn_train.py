# mnist_cnn_train.py
import tensorflow as tf
from tensorflow.keras.callbacks import ModelCheckpoint, TensorBoard

import mnist_data
import cnn_model

#quantidade de amostras processadas antes de atualizar os pesos do modelo
BATCH_SIZE = 50
#número de vezes que o modelo verá todo o conjunto de treinamento durante o processo
EPOCHS = 10

MODEL_PATH = "model/mnist_cnn3.h5"
LOG_DIR = "logs/train"

def train():
    x_train, y_train, x_val, y_val, x_test, y_test = mnist_data.prepare_MNIST_data()

    model = cnn_model.CNN()

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-4),
        loss=tf.keras.losses.SparseCategoricalCrossentropy(),
        metrics=["accuracy"]
    )

    model.summary()

    callbacks = [
        ModelCheckpoint(MODEL_PATH, save_best_only=True, monitor="val_accuracy"),
        TensorBoard(log_dir=LOG_DIR)
    ]

    model.fit(
        x_train, y_train,
        batch_size=BATCH_SIZE,
        epochs=EPOCHS,
        validation_data=(x_val, y_val),
        callbacks=callbacks
    )

    test_loss, test_acc = model.evaluate(x_test, y_test)
    print(f"Test accuracy: {test_acc:.4f}")

if __name__ == "__main__":
    train()