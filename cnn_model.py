# cnn_model.py
import tensorflow as tf
from tensorflow.keras import layers, models

def CNN():
    model = models.Sequential([
        #imagem do canal de entrada 28x28x1, ou seja, apenas 1 canal de cor
        #como é classificação de dígitos, não precisamos de mais canais
        #se fosse uma imagem colorida, teríamos 3 canais (RGB)
        layers.Input(shape=(28, 28, 1)),

        #primeira camada convolucional com 32 filtros, kernel de 5x5
        #função de ativação ReLU elimina valores negativos, evitando problemas de gradiente
        #padding "same" mantém o tamanho da imagem, ou seja, 28x28
        layers.Conv2D(32, (5, 5), strides=(1, 1), activation="relu", padding="same"),
        #reduz o tamanho da imagem pela metade, ou seja, de 28x28x32 para 14x14x32
        layers.MaxPooling2D((2, 2), strides=(2, 2)),

        layers.Conv2D(64, (3, 3), strides=(1, 1), activation="relu", padding="same"),
        layers.MaxPooling2D((2, 2), strides=(1, 1)),                                            #tem que rodar dnv pq mudei aquiii


        #transforma as camadas convolucionais em um vetor unidimensional para a camada densa 3136
        layers.Flatten(),
        layers.Dense(256, activation="relu"),
        layers.Dropout(0.5),

        layers.Dense(10, activation="softmax")
    ])

    return model