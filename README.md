import numpy as np
from scipy.stats import mode
from sklearn.model_selection import train_test_split
import pandas as pd
class KNNClassifier:
def __init__(self, k=3):
self.k = k
def fit(self, X, y):
self.X_train = X
self.y_train = y
def predict(self, X):
predictions = []
for x in X:
distances = [np.sqrt(np.sum((x - self.X_train[i])**2)) for i in range(len(self.X_train))]
k_indices = np.argsort(distances)[:self.k]
k_nearest_labels = [self.y_train[i] for i in k_indices]
predictions.append(mode(k_nearest_labels)[0])
return np.array(predictions)
from sklearn.datasets import load_iris
iris = load_iris()
X_train, X_test, y_train, y_test = train_test_split(iris.data, iris.target, test_size=0.2,
random_state=42)
knn = KNNClassifier(k=3)
knn.fit(X_train, y_train)
preds = knn.predict(X_test)
print("Predictions:", preds)
