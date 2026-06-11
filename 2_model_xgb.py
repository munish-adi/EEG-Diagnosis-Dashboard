import numpy as np
import joblib
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score

# 1. Load the preprocessed data
X_train = np.load('saved_models/processed_data/X_train.npy')
y_train = np.load('saved_models/processed_data/y_train.npy')
X_test = np.load('saved_models/processed_data/X_test.npy')
y_test = np.load('saved_models/processed_data/y_test.npy')

print("Training XGBoost...")

# 2. Initialize the model
# To use your GPU later, just change it to: XGBClassifier(device='cuda', random_state=42)
model = XGBClassifier(random_state=42)

# 3. Train
model.fit(X_train, y_train)

# 4. Predict and Evaluate
y_pred = model.predict(X_test)
print(f"XGBoost Accuracy: {accuracy_score(y_test, y_pred):.4f}")

# 5. Save the model
joblib.dump(model, 'saved_models/model_xgb.joblib')
print("Model successfully saved to saved_models/model_xgb.joblib")