import tensorflow as tf
from tensorflow import keras
from keras import layers


def build(mean, variance, *, event_probability=False):
    inputs = keras.Input((40,len(mean)))
    normalized = layers.Normalization(mean=mean, variance=variance)(inputs)
    local = layers.Conv1D(32,5,padding="same",activation="gelu")(normalized)
    # Fixed sinusoidal positions, serialized with the model.
    import numpy as np
    phase = np.arange(40)[:,None] / 10000**(2*(np.arange(32)//2)/32)
    position = np.where(np.arange(32)%2,np.cos(phase),np.sin(phase)).astype("float32")
    encoded = keras.ops.add(local,position)
    attention = layers.MultiHeadAttention(num_heads=4,key_dim=8)(encoded,encoded)
    x = layers.LayerNormalization()(encoded+attention)
    ff = layers.Dense(32)(layers.Dense(64,activation="gelu")(x))
    x = layers.LayerNormalization()(x+ff)
    output = layers.Dense(2,activation="sigmoid" if event_probability else "softplus")(layers.GlobalAveragePooling1D()(x))
    model = keras.Model(inputs,output)
    model.compile(optimizer="adam",loss="binary_crossentropy" if event_probability else keras.losses.Huber())
    return model
