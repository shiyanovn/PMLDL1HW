import pickle
from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression
import os

X, y = load_breast_cancer(return_X_y=True)
model = LogisticRegression(max_iter=1000)
model.fit(X, y)

os.makedirs('../../models', exist_ok=True)
with open('../../models/model.pkl', 'wb') as f:
    pickle.dump(model, f)
