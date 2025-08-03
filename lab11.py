# ANN on hugging face dataset for face detection
from datasets import load_dataset
from PIL import Image
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential, Model
from tensorflow.keras.layers import Flatten, Dense, Dropout, Input, Conv2D, MaxPooling2D
import matplotlib.pyplot as plt

data= load_dataset('myvision/gender-classification')
label_map= {0:'female', 1: 'male'}

def preprocess(example):
    img= example['image'].resize((64, 64)).convert('RGB')
    img= np.array(img)/ 255.0
    label= example['label']
    return img, label

def load_data(data):
    images=[]
    labels=[]
    for item in data:
        img, label= preprocess(item)
        images.append(img)
        labels.append(label)
    return np.array(images), np.array(labels)

X_train, y_train= load_data(data['train'])
X_test, y_test= load_data(data['test'])

input_layer= Input(shape=(64,64,3))
x= Conv2D(32, kernel_size=(3,3), activation='relu')(input_layer)
x= MaxPooling2D(pool_size=(2,2))(x)
x= Dropout(0.25)(x)
x= Conv2D(64, kernel_size=(3,3), activation='relu')(x)
x= MaxPooling2D(pool_size=(2,2))(x)
x= Dropout(0.2)(x)
x= Conv2D(128, kernel_size=(3,3), activation='relu')(x)
x= MaxPooling2D(pool_size=(2,2))(x)
x= Flatten()(x)
x= Dense(128, activation='relu')(x)
x= Dropout(0.1)(x)
x= Dense(1, activation='sigmoid')(x)

#For ANN:
# x= Flatten()(input_layer)
# x= Dense(128, activation='relu')(x)
# x= Dropout(0.5)(x)
# x= Dense(1, activation='sigmoid')(x)

model= Model(inputs= input_layer, outputs=x)
model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
hist= model.fit(X_train, y_train, epochs=10, batch_size=64, validation_data=(X_test, y_test))
loss, accuracy= model.evaluate(X_test, y_test)
print(loss)
print(accuracy)

y_pred_prob= model.predict(X_test)
print(y_pred_prob.shape)
y_pred= (y_pred_prob>0.5).astype('int').flatten()

plt.figure(figsize=(10,5))

num_samples= 10
indices= np.random.choice(len(X_test), num_samples, replace=False)

for i, idx in enumerate(indices):
    plt.subplot(2,5, i+1)
    img= X_test[idx]
    true= label_map[y_test[idx]]
    pred= label_map[y_pred[idx]]
    plt.imshow(img)
    plt.title(f"True: {true}\n Predicted: {pred}")
    plt.axis('off')

plt.tight_layout()
plt.show()

