from fastapi import FastAPI, Request, Form
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
import joblib
import json
import pandas as pd

app = FastAPI(title="Fraud Detection API")

model = joblib.load("model/model_fraud_xgb.pkl")
scaler = joblib.load("model/model_scaler.pkl")
columns = joblib.load("model/model_columns.pkl")

with open("model/sample_transactions.json") as f:
    data = json.load(f)
    samples = data["transactions"]
    true_labels = data["true_labels"]

templates = Jinja2Templates(directory="templates")

@app.get("/", response_class=HTMLResponse)
def home(request: Request):
    return templates.TemplateResponse(request, "index.html", {
        "result": None, "samples": list(samples.keys())
    })

@app.post("/predict", response_class=HTMLResponse)
def predict(request: Request, sample_choice: str = Form(...),
            amount_override: float = Form(None)):
    row = samples[sample_choice].copy()
    if amount_override is not None:
        row['Amount'] = amount_override

    df_input = pd.DataFrame([row])[columns]
    df_input[['Time', 'Amount']] = scaler.transform(df_input[['Time', 'Amount']])

    prediction = model.predict(df_input)[0]
    probability = model.predict_proba(df_input)[0][1]
    model_says = "FRAUD" if prediction == 1 else "LEGITIMATE"
    actual = true_labels[sample_choice]
    correct = (model_says == "FRAUD" and actual == "Fraud") or (model_says == "LEGITIMATE" and actual == "Legitimate")

    result = {
        "prediction": model_says,
        "probability": f"{probability:.2%}",
        "true_label": actual,
        "correct": correct,
        "amount_used": f"{row['Amount']:.2f}",
        "time_used": f"{row['Time']:.0f}"
    }
    return templates.TemplateResponse(request, "index.html", {
        "result": result, "samples": list(samples.keys())
    })