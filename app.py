from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import pandas as pd
import joblib
import os

# ==========================================================
# Credit Card Fraud Detection API
# Developer : Phani Amit
# Model      : Random Forest Classifier
# ==========================================================

MODEL_PATH = "fraud_model.pkl"

if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError("fraud_model.pkl not found.")

model = joblib.load(MODEL_PATH)

app = FastAPI(
    title="Credit Card Fraud Detection API",
    description="""
A FastAPI application for predicting fraudulent credit card
transactions using a trained Random Forest Classifier.

Endpoints
---------
GET  /
GET  /health
GET  /predict
POST /predict
""",
    version="1.0.0"
)

# ==========================================================
# Request Model
# ==========================================================

class Transaction(BaseModel):
    features: list[float]

# ==========================================================
# Dataset Feature Names
# ==========================================================

FEATURE_NAMES = [
    "Time",
    "V1","V2","V3","V4","V5","V6","V7","V8","V9","V10",
    "V11","V12","V13","V14","V15","V16","V17","V18","V19","V20",
    "V21","V22","V23","V24","V25","V26","V27","V28",
    "Amount"
]

# ==========================================================
# Home Endpoint
# ==========================================================

@app.get("/")
def home():
    return {
        "Project": "Credit Card Fraud Detection API",
        "Developer": "Phani Amit",
        "Model": "Random Forest Classifier",
        "Status": "Running Successfully",
        "Swagger": "/docs"
    }

# ==========================================================
# Health Endpoint
# ==========================================================

@app.get("/health")
def health():
    return {
        "Status": "Healthy",
        "Model Loaded": True
    }

# ==========================================================
# Browser Friendly Predict Endpoint
# ==========================================================

@app.get("/predict")
def predict_info():
    return {
        "Project": "Credit Card Fraud Detection",
        "Status": "Prediction Endpoint Ready",
        "Method": "POST",
        "Message": "Open /docs and use POST /predict with 30 features."
    }
# ==========================================================
# Prediction Endpoint
# ==========================================================

@app.post("/predict")
def predict(transaction: Transaction):

    # Validate number of features
    if len(transaction.features) != 30:
        raise HTTPException(
            status_code=400,
            detail=f"Expected exactly 30 features, but received {len(transaction.features)}."
        )

    try:
        # Convert input into DataFrame
        input_data = pd.DataFrame(
            [transaction.features],
            columns=FEATURE_NAMES
        )

        # Predict
        prediction = model.predict(input_data)[0]

        # Confidence
        probability = model.predict_proba(input_data)[0]

        fraud_probability = round(probability[1] * 100, 2)
        legitimate_probability = round(probability[0] * 100, 2)

        if prediction == 1:
            result = "Fraud"
            confidence = fraud_probability
        else:
            result = "Legitimate"
            confidence = legitimate_probability

        return {
            "Prediction": result,
            "Confidence": f"{confidence}%",
            "Fraud Probability": f"{fraud_probability}%",
            "Legitimate Probability": f"{legitimate_probability}%"
        }

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Prediction failed: {str(e)}"
        )