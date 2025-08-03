# Real time clustering on video/webcam

import cv2
import numpy as np
from sklearn.cluster import KMeans
from tensorflow.keras.datasets import mnist
import matplotlib.pyplot as plt

(X_train, y_train), (_,_)= mnist.load_data()

def kmeans(frame, k=5):
    img= cv2.resize(frame, (320, 240))
    img= cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img_r= img.reshape((-1,3))


    kmeans= KMeans(n_clusters=k, random_state=42, n_init='auto')
    kmeans.fit(img_r)
    clustered= kmeans.cluster_centers_[kmeans.labels_]

    clustered_img= clustered.reshape(img.shape).astype(np.uint8)
    clustered_img=  cv2.cvtColor(clustered_img, cv2.COLOR_RGB2BGR)
    return clustered_img

images= X_train[:4]

for i, image in enumerate(images):
    plt.subplot(4,2, 2*i+1)
    plt.imshow(image, cmap='gray')
    plt.title('Original')
    plt.axis('off')

    clustered= kmeans(image)
    plt.subplot(4,2, 2*i+2)
    plt.imshow(clustered, cmap='gray')
    plt.title('Clustered')
    plt.axis('off')

plt.tight_layout()
plt.show()