# K Means clustering on a folder of images to fetch real-time image data
import cv2
import numpy as np
from sklearn.cluster import KMeans
import os

def kmeans(frame, k=3):
    img= cv2.resize(frame, (320, 240))
    img= cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    img_r= img.reshape((-1,3))
    kmeans= KMeans(n_clusters=k, random_state=42, n_init='auto')
    kmeans.fit(img_r)
    clustered= kmeans.cluster_centers_[kmeans.labels_]

    clustered_img= clustered.reshape(img.shape).astype(np.uint8)
    clustered_img= cv2.cvtColor(clustered_img, cv2.COLOR_RGB2BGR)

    return clustered_img

folder_path= r'C:\Users\Harshita\OneDrive\Pictures\Screenshots'

image_files= [f for f in os.listdir(folder_path) if f.lower().endswith(('.jpg','.jpeg','.png'))]

for image_name in image_files:
    image_path=os.path.join(folder_path, image_name)
    img= cv2.imread(image_path)

    clustered_img= kmeans(img)
    side_by_side= np.hstack((cv2.resize(img, (320, 240)), cv2.resize(clustered_img, (320, 240))))
    cv2.imshow('Original vs Clustered', side_by_side)
    cv2.waitKey(500)

cv2.destroyAllWindows()


    