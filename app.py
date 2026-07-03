from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel
import pandas as pd
import joblib
import os

MODEL_PATH = "fraud_model.pkl"

if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError("fraud_model.pkl not found.")

model = joblib.load(MODEL_PATH)

app = FastAPI(
    title="Credit Card Fraud Detection",
    version="2.0.0"
)

app.mount("/static", StaticFiles(directory="static"), name="static")
templates = Jinja2Templates(directory="templates")

FEATURE_NAMES = [
    "Time",
    "V1","V2","V3","V4","V5","V6","V7","V8","V9","V10",
    "V11","V12","V13","V14","V15","V16","V17","V18","V19","V20",
    "V21","V22","V23","V24","V25","V26","V27","V28",
    "Amount"
]

class Transaction(BaseModel):
    features: list[float]

class FormInput(BaseModel):
    time: float
    amount: float
    v1: float
    v2: float
    v3: float

@app.get("/", response_class=HTMLResponse)
async def index(request: Request):
    return templates.TemplateResponse(
    request=request,
    name="index.html",
    context={}
)
    

@app.get("/health")
def health():
    return {
        "status":"Healthy",
        "model":"Random Forest"
    }

@app.get("/predict")
def predict_info():
    return {
        "message":"Use POST /predict or the web interface."
    }

@app.post("/predict")
def predict(transaction: Transaction):

    if len(transaction.features)!=30:
        raise HTTPException(
            status_code=400,
            detail="Exactly 30 features required."
        )

    df=pd.DataFrame(
        [transaction.features],
        columns=FEATURE_NAMES
    )

    pred=model.predict(df)[0]
    proba=model.predict_proba(df)[0]

    fraud=round(proba[1]*100,2)
    legit=round(proba[0]*100,2)

    return{
        "Prediction":"Fraud" if pred==1 else "Legitimate",
        "Confidence":f"{max(fraud,legit)}%",
        "Fraud Probability":f"{fraud}%",
        "Legitimate Probability":f"{legit}%"
    }

@app.post("/predict-form")
def predict_form(data: FormInput):

    features=[
        data.time,
        data.v1,
        data.v2,
        data.v3,

        1.378155,
        -0.338321,
        0.462388,
        0.239599,
        0.098698,
        0.363787,
        0.090794,
        -0.551600,
        -0.617801,
        -0.991390,
        -0.311169,
        1.468177,
        -0.470401,
        0.207971,
        0.025791,
        0.403993,
        0.251412,
        -0.018307,
        0.277838,
        -0.110474,
        0.066928,
        0.128539,
        -0.189115,
        0.133558,
        -0.021053,

        data.amount
    ]

    df=pd.DataFrame([features],columns=FEATURE_NAMES)

    pred=model.predict(df)[0]
    proba=model.predict_proba(df)[0]

    fraud=round(proba[1]*100,2)
    legit=round(proba[0]*100,2)

    return{
        "prediction":"Fraud" if pred==1 else "Legitimate",
        "confidence":max(fraud,legit),
        "fraud_probability":fraud,
        "legitimate_probability":legit
    }