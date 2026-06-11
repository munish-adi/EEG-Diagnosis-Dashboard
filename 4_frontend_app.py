import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# --- 1. Page Configuration ---
st.set_page_config(page_title="Alzheimer's EEG Dashboard", page_icon="🧠", layout="wide")


# --- 2. Load Models & Scaler (Cached for Speed) ---
@st.cache_resource
def load_ml_artifacts():
    artifacts = {'models': {}, 'scaler': None}

    # Load Scaler
    try:
        artifacts['scaler'] = joblib.load('saved_models/eeg_scaler.joblib')
    except Exception as e:
        st.error(f"Could not load scaler. Ensure '1_data_preprocessing.py' was run. Error: {e}")
        return artifacts

    # Define the models we expect
    expected_models = {
        'K-Nearest Neighbors': 'model_knn.joblib',
        'Support Vector Machine': 'model_svm.joblib',
        'Decision Tree': 'model_dt.joblib',
        'Random Forest': 'model_rf.joblib',
        'Naive Bayes': 'model_nb.joblib',
        'XGBoost': 'model_xgb.joblib'
    }

    # Load available models
    for name, filename in expected_models.items():
        filepath = os.path.join('saved_models', filename)
        if os.path.exists(filepath):
            artifacts['models'][name] = joblib.load(filepath)

    return artifacts


artifacts = load_ml_artifacts()
scaler = artifacts['scaler']
models = artifacts['models']

# --- 3. Sidebar UI ---
st.sidebar.title("⚙️ Dashboard Controls")
st.sidebar.markdown("Upload your EEG patient data (CSV) to begin.")

uploaded_file = st.sidebar.file_uploader("Upload Dataset", type=["csv", "xlsx"])

if not models:
    st.warning("⚠️ No trained models found in 'saved_models/'. Please run your model training scripts.")
    st.stop()

selected_model_name = st.sidebar.selectbox("🤖 Select ML Model", options=list(models.keys()))
active_model = models[selected_model_name]

# --- 4. Main Dashboard ---
st.title("🧠 Alzheimer's Detection via EEG")

if uploaded_file is not None:
    # Read the data
    # UPDATE THIS BLOCK: Check extension and read accordingly
    if uploaded_file.name.endswith('.csv'):
        df = pd.read_csv(uploaded_file)
    elif uploaded_file.name.endswith('.xlsx'):
        df = pd.read_excel(uploaded_file, engine='openpyxl')

    st.write(f"**Dataset Loaded:** {df.shape[0]} rows, {df.shape[1]} columns")
    with st.expander("Preview Raw Data"):
        st.dataframe(df.head())

    # --- Feature Engineering & Processing ---
    target_col = 'status'
    has_labels = target_col in df.columns

    # Separate features from target if target exists
    if has_labels:
        X_raw = df.drop(columns=[target_col])
        y_true = df[target_col]
    else:
        X_raw = df
        y_true = None

    # Check if the data is already engineered or needs extraction
    if 'mean_amplitude' not in X_raw.columns:
        st.info("Raw EEG channels detected. Extracting statistical features...")
        X = pd.DataFrame()
        X['mean_amplitude'] = X_raw.mean(axis=1)
        X['std_amplitude'] = X_raw.std(axis=1)
        X['max_amplitude'] = X_raw.max(axis=1)
        X['min_amplitude'] = X_raw.min(axis=1)
    else:
        X = X_raw[['mean_amplitude', 'std_amplitude', 'max_amplitude', 'min_amplitude']]

    # Scale the features
    X_scaled = scaler.transform(X)

    # --- Run Inference ---
    with st.spinner(f'Running predictions using {selected_model_name}...'):
        predictions = active_model.predict(X_scaled)

    # Add predictions to the dataframe for display
    df_results = df.copy()
    df_results['Predicted_Status'] = predictions

    st.markdown("---")

    # --- Visualization & Metrics ---
    if has_labels:
        st.subheader(f"📊 {selected_model_name} Performance Metrics")

        # Calculate Metrics
        acc = accuracy_score(y_true, predictions)
        cm = confusion_matrix(y_true, predictions)

        # Layout: 3 Columns
        col1, col2, col3 = st.columns([1, 2, 2])

        with col1:
            st.metric(label="Overall Accuracy", value=f"{acc * 100:.2f}%")
            st.markdown("**Classification Report:**")
            report_dict = classification_report(y_true, predictions, output_dict=True)
            report_df = pd.DataFrame(report_dict).transpose()
            st.dataframe(report_df.style.format("{:.3f}"))

        with col2:
            st.markdown("**Confusion Matrix:**")
            fig, ax = plt.subplots(figsize=(5, 4))
            sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=False,
                        xticklabels=['Negative (0)', 'Positive (1)'],
                        yticklabels=['Negative (0)', 'Positive (1)'])
            plt.ylabel('Actual Status')
            plt.xlabel('Predicted Status')
            st.pyplot(fig)

        with col3:
            st.markdown("**Prediction Distribution:**")
            fig2, ax2 = plt.subplots(figsize=(5, 4))
            sns.countplot(x=predictions, palette='Set2')
            plt.xticks([0, 1], ['Negative (0)', 'Positive (1)'])
            plt.ylabel('Number of Patients')
            plt.xlabel('Predicted Class')
            st.pyplot(fig2)

    else:
        # If no ground truth is provided, just show the prediction distribution
        st.subheader(f"📊 {selected_model_name} Prediction Results")
        col1, col2 = st.columns([1, 2])

        with col1:
            pos_cases = (predictions == 1).sum()
            neg_cases = (predictions == 0).sum()
            st.metric("Total Patients Processed", len(predictions))
            st.metric("Predicted Positive (Alzheimer's)", pos_cases)
            st.metric("Predicted Negative", neg_cases)

        with col2:
            fig, ax = plt.subplots(figsize=(6, 4))
            sns.countplot(x=predictions, palette='Set2')
            plt.xticks([0, 1], ['Negative (0)', 'Positive (1)'])
            plt.ylabel('Number of Patients')
            plt.xlabel('Predicted Class')
            st.pyplot(fig)

    st.markdown("### 📥 Output Data")
    st.dataframe(df_results)

else:
    st.info("Waiting for dataset upload... Please use the sidebar to upload a CSV file.")