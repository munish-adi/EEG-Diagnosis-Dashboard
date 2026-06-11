import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import joblib
import os


def prepare_data():
    data_path = 'data/AD_all_patients.csv'
    target_col = 'status'

    print("Loading dataset...")
    df = pd.read_csv(data_path)

    if target_col not in df.columns:
        raise ValueError(f"Column '{target_col}' not found.")

    X_raw = df.drop(target_col, axis=1)
    y = df[target_col]

    print("Extracting features...")
    X = pd.DataFrame()
    X['mean_amplitude'] = X_raw.mean(axis=1)
    X['std_amplitude'] = X_raw.std(axis=1)
    X['max_amplitude'] = X_raw.max(axis=1)
    X['min_amplitude'] = X_raw.min(axis=1)

    print("Splitting and Scaling data...")
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # Save the processed data and scaler
    os.makedirs('saved_models/processed_data', exist_ok=True)
    joblib.dump(scaler, 'saved_models/eeg_scaler.joblib')

    np.save('saved_models/processed_data/X_train.npy', X_train_scaled)
    np.save('saved_models/processed_data/X_test.npy', X_test_scaled)
    np.save('saved_models/processed_data/y_train.npy', y_train)
    np.save('saved_models/processed_data/y_test.npy', y_test)

    print("Data processing complete. Scaler and matrices saved.")


if __name__ == "__main__":
    prepare_data()