# Supervised learning using CNN on MNIST 

from tensorflow.keras.datasets import mnist
from tensorflow.keras.models import Model, Sequential
from tensorflow.keras.layers import Conv2D, Flatten, Dense, Dropout, MaxPooling2D
from tensorflow.keras.utils import to_categorical
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix
import seaborn as sns

(X_train, y_train), (X_test, y_test)= mnist.load_data()

X_train= np.expand_dims(X_train, axis=-1)
X_test= np.expand_dims(X_test, axis=-1)

X_train= X_train.astype(np.float32)/255.0
X_test= X_test.astype(np.float32)/ 255.0

y_train_cat= to_categorical(y_train, num_classes=10)
y_test_cat= to_categorical(y_test, num_classes=10)

model= Sequential()
model.add(Conv2D(32, kernel_size=(3,3), activation='relu', input_shape=(28,28,1)))
model.add(MaxPooling2D(pool_size=(2,2)))
model.add(Dropout(0.25))
model.add(Conv2D(64, kernel_size=(3,3), activation='relu'))
model.add(MaxPooling2D(pool_size=(2,2)))
model.add(Dropout(0.25))
model.add(Conv2D(128, kernel_size=(3,3), activation='relu'))
model.add(Flatten())
model.add(Dense(128, activation='relu'))
model.add(Dense(10, activation='softmax'))

model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
hist= model.fit(X_train, y_train_cat, epochs=5, batch_size=32, validation_data= (X_test, y_test_cat))
loss, accuracy= model.evaluate(X_test, y_test_cat)
print(loss)
print(accuracy)

accuracy= hist.history['accuracy']
val_acc= hist.history['val_accuracy']

plt.figure(figsize=(10,6))
plt.plot(accuracy)
plt.plot(val_acc)
plt.legend(['Train', 'Test'])
plt.show()

predictions= model.predict(X_test)
pred= np.argmax(predictions, axis=1)

num_samples=10
indices= np.random.choice(len(X_test), num_samples, replace=False)
plt.figure(figsize=(15, 5))

for i in range(10):
    plt.subplot(2,5, i+1)
    plt.imshow(X_test[i].reshape(28,28), cmap='gray')
    plt.title(f"Predicted: {pred[i]}, Actual:{y_test[i]}")
    plt.axis('off')
plt.suptitle("Sample predictions")
plt.tight_layout()
plt.show()

cm= confusion_matrix(y_test, pred)
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
plt.show()

