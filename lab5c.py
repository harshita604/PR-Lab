# Supervised learning using SVM on load_digits dataset

from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

data= load_digits()
X,y= data.data, data.target

X_train, X_test, y_train, y_test= train_test_split(X,y, test_size=0.3, random_state=42)

svm= SVC(kernel='rbf', gamma=0.001, C=1)
svm.fit(X_train, y_train)
y_pred= svm.predict(X_test)
accuracy= accuracy_score(y_test, y_pred)
print(accuracy)
cm= confusion_matrix(y_test, y_pred)

sns.heatmap(cm, annot=True, fmt='d',cmap='Blues')
plt.show()

fig, axes= plt.subplots(2,5, figsize=(10,5))
for ax, image, label, pred in zip(axes.ravel(), X_test, y_test, y_pred):
    ax.imshow(image.reshape(8,8), cmap='gray')
    ax.set_title(f"True: {label}\n Predicted: {pred}")
    ax.axis('off')
plt.tight_layout()
plt.show()