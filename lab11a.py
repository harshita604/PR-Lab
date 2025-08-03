import tensorflow as tf
from tensorflow.keras.models import Model, Sequential
from tensorflow.keras.layers import Flatten, Dense, Conv2D, MaxPooling2D, Input, Dropout
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
import os
from sklearn.model_selection import train_test_split

folder= r'C:\Users\Harshita\Downloads\UTKFace'

def load_data(max_size=None):
    files= os.listdir(folder)
    images= []
    labels= []
    if max_size:
        files= files[: max_size]
    
    for file in files:
        try:
            age, gender, _,_= file.split("_")
            gender= int(gender)
            image_path= os.path.join(folder, file)
            img= Image.open(image_path).resize((64,64)).convert('RGB')
            img= np.array(img)/225.0
            images.append(img)
            labels.append(gender)
        except Exception as e:
            continue
    return np.array(images), np.array(labels)

X,y = load_data()
X_train, X_test, y_train, y_test= train_test_split(X,y, test_size=0.2, random_state=42)

input_layer= Input(shape=(64,64,3))

x= Conv2D(32, kernel_size=(3,3), activation='relu')(input_layer)
x= MaxPooling2D(pool_size=(2,2))(x)
x=Conv2D(64, kernel_size=(3,3), activation='relu')(x)
x=MaxPooling2D(pool_size=(2,2))(x)
x=Dropout(0.25)(x)
x=Flatten()(x)
x=Dense(128, activation='relu')(x)
x=Dropout(0.1)(x)
x=Dense(1, activation='sigmoid')(x)

model= Model(inputs= input_layer, outputs=x)
model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
hist= model.fit(X_train, y_train, batch_size=64, epochs=5, validation_data=(X_test, y_test))
loss, accuracy= model.evaluate(X_test, y_test)
print(loss)
print(accuracy)

y_pred_probs= model.predict(X_test)
label_map= {1:'Female', 0:'Male'}

y_pred= (y_pred_probs>0.5).astype('int').flatten()
plt.figure(figsize=(10,5))
num_samples= 10
indices= np.random.choice(len(X_test), num_samples, replace=False)

for i, idx in enumerate(indices):
    plt.subplot(2,5,i+1)
    img= X_test[idx]
    true= label_map[y_test[idx]]
    pred= label_map[y_pred[idx]]
    plt.imshow(img)
    plt.title(f"True: {true}\n Predicted: {pred}")
    plt.axis('off')

plt.tight_layout()
plt.show()

