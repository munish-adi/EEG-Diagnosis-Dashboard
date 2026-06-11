import numpy as np
import joblib
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score

X_train = np.load('saved_models/processed_data/X_train.npy')
y_train = np.load('saved_models/processed_data/y_train.npy')
X_test = np.load('saved_models/processed_data/X_test.npy')
y_test = np.load('saved_models/processed_data/y_test.npy')

print("Training KNN...")
model = KNeighborsClassifier()
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
print(f"KNN Accuracy: {accuracy_score(y_test, y_pred):.4f}")

joblib.dump(model, 'saved_models/model_knn.joblib')
print("Model saved to saved_models/model_knn.joblib")