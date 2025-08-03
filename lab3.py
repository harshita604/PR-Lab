import numpy as np
from scipy.spatial.distance import mahalanobis

def compute(p1,p2):
    p1= np.array(p1)
    p2= np.array(p2)
    centroid1= np.mean(p1, axis=0)
    centroid2= np.mean(p2, axis=0)
    combined_points= np.vstack((p1, p2))
    cov= np.cov(combined_points.T)
    try:
        inv_cov= np.linalg.inv(cov)
    except:
        raise ValueError ('Single covariance matrix')
    distance= mahalanobis(centroid1, centroid2, inv_cov)
    return distance

p1= np.array([[2,5], [1,5], [3,5], [3,8]])
p2= np.array([[3,7],[4,7],[2,6],[9,5]])
distance= compute(p1, p2)
print(distance)
