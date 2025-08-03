# Unsupervised learning on load_digits dataset from sklearn

import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, adjusted_rand_score
import seaborn as sns

data= load_digits()   
X, y= data.data, data.target
label_names= data.target_names

X_train, X_test, y_train, y_test= train_test_split(X,y, test_size=0.2, random_state=42)

kmeans= KMeans(n_clusters=10, random_state=42)
labels= kmeans.fit_predict(X)

plt.figure(figsize=(10,5))

for i in range(10):
    plt.subplot(2,5,i+1)
    plt.imshow(data.images[i])
    plt.title(f"Cluster: {labels[i]}")
    plt.axis('off')

plt.show()


ari= adjusted_rand_score(y, labels)
print(ari)
cm= confusion_matrix(y, labels)
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
plt.show()

