# EEG-Diagnosis-Dashboard

Machine Learning-based Alzheimer's Disease Detection using EEG (Electroencephalogram) signal analysis with an interactive Streamlit dashboard and Flask API.

## Overview

Alzheimer's Disease (AD) is a progressive neurological disorder that affects memory, cognition, and daily functioning. Early detection can significantly improve treatment planning and patient outcomes.

This project leverages EEG signal data and machine learning algorithms to classify patients as Alzheimer's-positive or Alzheimer's-negative. The system includes:

* EEG data preprocessing pipeline
* Feature extraction from raw EEG signals
* Multiple machine learning models
* REST API for inference
* Interactive Streamlit dashboard for visualization and analysis

---

## Features

✅ EEG signal preprocessing

✅ Statistical feature extraction

✅ Multiple machine learning algorithms

✅ Model performance comparison

✅ Flask REST API

✅ Interactive Streamlit dashboard

✅ Confusion matrix visualization

✅ Classification reports

✅ CSV and Excel dataset support

---

## Machine Learning Models

The following models are implemented and evaluated:

| Model                  | Description                   |
| ---------------------- | ----------------------------- |
| Decision Tree          | Tree-based classification     |
| Random Forest          | Ensemble learning approach    |
| K-Nearest Neighbors    | Distance-based classification |
| Support Vector Machine | Margin-based classifier       |
| Naive Bayes            | Probabilistic classifier      |
| XGBoost                | Gradient boosting ensemble    |

---

## Project Architecture

```text
EEG Dataset
     │
     ▼
Data Preprocessing
     │
     ▼
Feature Engineering
     │
     ▼
Feature Scaling
     │
     ▼
Model Training
     │
     ▼
Model Evaluation
     │
     ▼
Flask API
     │
     ▼
Streamlit Dashboard
```

---

## Project Structure

```text
EEG-Diagnosis-Dashboard/
│
├── 1_data_preprocessing.py
├── 2_model_dt.py
├── 2_model_knn.py
├── 2_model_nb.py
├── 2_model_rf.py
├── 2_model_svm.py
├── 2_model_xgb.py
│
├── 3_backend_api.py
├── 4_frontend_app.py
│
├── notebooks/
│   └── cognitive_model.ipynb
│
├── requirements.txt
├── README.md
│
├── data/
└── saved_models/
```

---

## Feature Engineering

Raw EEG channels are transformed into statistical features:

* Mean Amplitude
* Standard Deviation
* Maximum Amplitude
* Minimum Amplitude

These features are then standardized before model training.

---

## Installation

### Clone Repository

```bash
git clone https://github.com/your-username/EEG-Diagnosis-Dashboard.git
cd EEG-Diagnosis-Dashboard
```

### Create Virtual Environment

```bash
python -m venv .venv
source .venv/bin/activate
```

### Install Dependencies

```bash
pip install -r requirements.txt
```

---

## Training Models

### Step 1: Data Preprocessing

```bash
python 1_data_preprocessing.py
```

### Step 2: Train Models

```bash
python 2_model_dt.py
python 2_model_knn.py
python 2_model_nb.py
python 2_model_rf.py
python 2_model_svm.py
python 2_model_xgb.py
```

Trained models will be stored inside:

```text
saved_models/
```

---

## Running the Dashboard

```bash
streamlit run 4_frontend_app.py
```

Open:

```text
http://localhost:8501
```

---

## Running the API

```bash
python 3_backend_api.py
```

API endpoint:

```text
POST /predict
```

Example request:

```json
{
  "mean_amplitude": 0.35,
  "std_amplitude": 0.12,
  "max_amplitude": 0.92,
  "min_amplitude": -0.41
}
```

Example response:

```json
{
  "prediction": 1,
  "status": "success"
}
```

---

## Dashboard Capabilities

* Upload EEG datasets (CSV / XLSX)
* Select machine learning model
* Generate predictions
* View confusion matrix
* Analyze classification metrics
* Compare model performance
* Export prediction results

---

## Technologies Used

### Machine Learning

* Scikit-Learn
* XGBoost
* NumPy
* Pandas

### Backend

* Flask

### Frontend

* Streamlit

### Visualization

* Matplotlib
* Seaborn

---

## Future Improvements

* Deep Learning Models (CNN/LSTM)
* Real-Time EEG Streaming
* Explainable AI (SHAP/LIME)
* Docker Deployment
* Cloud Hosting
* Multi-Class Cognitive Disorder Detection

---

## Results

The project compares multiple machine learning algorithms on EEG-derived features and provides an interactive environment for evaluating diagnostic performance.

---


