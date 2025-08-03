
import numpy as np
import tensorflow as tf
from tensorflow.keras.datasets import mnist
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Flatten, Dense
import skfuzzy as fuzz

(x_train, y_train), (x_test, y_test) = mnist.load_data()
x_train, x_test = x_train / 255.0, x_test / 255.0

model = Sequential([
    Flatten(input_shape=(28, 28)),
    Dense(128, activation='relu'),
    Dense(10, activation='softmax')  # softmax gives class probabilities
])
model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
model.fit(x_train, y_train, epochs=3, validation_split=0.1)



def fuzzy_classify(probs):
    labels = np.arange(10)
    fuzzy_membership = fuzz.interp_membership(labels, probs, labels)  # fuzzyfication
    return fuzzy_membership

# Simulate real-time classification
def fuzzy_classification(model, x_stream, n_samples=10):
    for i in range(n_samples):
        x = np.expand_dims(x_stream[i], axis=0)
        probs = model.predict(x, verbose=0)[0]
        fuzzy_probs = fuzzy_classify(probs)

        print(f"Sample {i+1}")
        print("Softmax:", np.round(probs, 2))
        print("Fuzzy Membership:", np.round(fuzzy_probs, 2))
        print("Predicted Digit:", np.argmax(probs))
        print("-" * 40)

fuzzy_classification(model, x_test, n_samples=10)
