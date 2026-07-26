# Fraud Detection Web App

## Overview
An interactive FastAPI web application demonstrating a trained XGBoost fraud detection model (89% precision, 84% recall, ROC-AUC 0.978) on real, unseen transactions from a held-out test set.

## Live Demo
https://fraud-detection-webapp-production.up.railway.app

Note: Hosted on Railway's free tier — may become inactive if trial credits are exhausted. See "Run Locally" instructions below as a fallback.

## How It Works
Since the underlying model relies on 28 anonymized PCA features (V1-V28) that can't be meaningfully typed in by a user, this demo lets users select real transactions from the test set (blind — fraud/legitimate status hidden until after prediction) and see whether the model correctly classifies them. Users can also override the transaction amount to observe how it affects the prediction.

The model won't always be right (89% precision, 84% recall means some predictions will be wrong) — the demo intentionally shows the ground-truth label alongside every prediction, including incorrect ones, rather than only showcasing successes.

## Tech Stack
- **Backend:** FastAPI, Python
- **Model:** XGBoost (hyperparameter-tuned via GridSearchCV), scikit-learn StandardScaler
- **Frontend:** Jinja2 templates, Tailwind CSS (CDN)
- **Deployment:** Railway

## Run Locally
```bash
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
uvicorn main:app --reload
```
Visit `http://127.0.0.1:8000`

## Related Project
Model training and evaluation: [fraud-detection](https://github.com/ZunainTahir/fraud-detection)

## Tools Used
Python, FastAPI, Uvicorn, scikit-learn, XGBoost, Jinja2, Tailwind CSS, Railway