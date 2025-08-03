# Real time clustering on video/webcam

import cv2
import numpy as np
from sklearn.cluster import KMeans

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

def process_video(video_path= None, k=5):
    cap= cv2.VideoCapture(0 if video_path is None else video_path)

    while True:
        ret, frame= cap.read()
        if not ret:
            break

        clustered_img= kmeans(frame, k=k)
        combined= np.hstack((cv2.resize(frame, (320, 240)), clustered_img))
        cv2.imshow('Original vs Clustered', combined)
        
        if cv2.waitKey(1) & 0xFF== ord('q'):
            break
    cap.release()
    cv2.destroyAllWindows()

process_video(video_path=None)  # setting video path none for webcam access
