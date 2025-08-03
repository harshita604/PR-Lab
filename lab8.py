# Lab8 FCM

import numpy as np
import matplotlib.pyplot as plt
import skfuzzy as fuzz

np.random.seed(42)
data= np.vstack((
    np.random.normal(loc=[2,2], scale=0.5, size=(50,2)),
    np.random.normal(loc=[6,6], scale=0.5, size=(50,2)),
    np.random.normal(loc=[10,2], scale=0.5, size=(50,2))
)).T

n_clusters=3

cntr, u, _,_,_,_,_= fuzz.cluster.cmeans(data, c=n_clusters, m=2, error=0.001, maxiter=1000, init=None)
cluster_labels= np.argmax(u, axis=0)

print(data[0, cluster_labels==0])
print(cntr)


plt.figure(figsize=(10,4))
for i in range(n_clusters):
    plt.scatter(data[0, cluster_labels==i], data[1, cluster_labels==i], label=f"Cluster {i+1}")

plt.scatter(cntr[:,0], cntr[:,1], s=200, marker='x', label='Centers')
plt.legend()
plt.show()

# df = pd.read_csv('iris.csv')

# # Select features: Petal length and Petal width (you can adjust this)
# data = df[['petal_length', 'petal_width']].to_numpy().T
# iris = load_iris()
# X = iris.data  # shape (150, 4)
# feature_names = iris.feature_names

# # Select two features: Petal length and petal width (indices 2 and 3)
# data = X[:, [2, 3]].T  # transpose to match (features, samples)

# # Number of clusters
# n_clusters = 3