from flask import Flask, request, jsonify
import joblib
import numpy as np
import pandas as pd

app = Flask(__name__)

# Load the saved scaler and the chosen 'best' model
try:
    scaler = joblib.load('saved_models/eeg_scaler.joblib')
    model = joblib.load('saved_models/model_rf.joblib')  # Using Random Forest as default
except Exception as e:
    print(f"Error loading model/scaler: {e}")


@app.route('/predict', methods=['POST'])
def predict():
    try:
        # Get JSON data from frontend request
        data = request.get_json()

        # In production, data might be raw EEG, so calculate features first.
        # For simplicity here, we assume the frontend sends the 4 calculated features.
        features = np.array([[
            data['mean_amplitude'],
            data['std_amplitude'],
            data['max_amplitude'],
            data['min_amplitude']
        ]])

        # Scale and Predict
        scaled_features = scaler.transform(features)
        prediction = model.predict(scaled_features)

        # Convert prediction (0 or 1 usually) to native Python int for JSON serialization
        result = int(prediction[0])

        return jsonify({'prediction': result, 'status': 'success'})

    except Exception as e:
        return jsonify({'error': str(e), 'status': 'failed'})


if __name__ == '__main__':
    # Run API on port 5000
    app.run(port=5000, debug=True)