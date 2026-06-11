import numpy as np
import joblib
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score

X_train = np.load('saved_models/processed_data/X_train.npy')
y_train = np.load('saved_models/processed_data/y_train.npy')
X_test = np.load('saved_models/processed_data/X_test.npy')
y_test = np.load('saved_models/processed_data/y_test.npy')

print("Training Decision Tree...")
model = DecisionTreeClassifier(random_state=42)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
print(f"Decision Tree Accuracy: {accuracy_score(y_test, y_pred):.4f}")

joblib.dump(model, 'saved_models/model_dt.joblib')