from fastapi import FastAPI
from pydantic import BaseModel
import joblib
import numpy as np
import pandas as pd

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "database_logreg.pkl"

#app = FastAPI(title="Diabetes Prediction API")

diabetes_logreg = joblib.load(MODEL_PATH)


class Patient(BaseModel):
    Pregnancies: int
    Glucose: int
    BloodPressure: int
    SkinThickness: int
    Insulin: int
    BMI: float
    DiabetesPedigreeFunction: float
    Age: int


@app.get("/")
def home():
    return {"message": "Diabetes API Running"}


@app.post("/predict")
def predict(data: Patient):
    values = pd.DataFrame([{
    "Pregnancies": data.Pregnancies,
    "Glucose": data.Glucose,
    "BloodPressure": data.BloodPressure,
    "SkinThickness": data.SkinThickness,
    "Insulin": data.Insulin,
    "BMI": data.BMI,
    "DiabetesPedigreeFunction": data.DiabetesPedigreeFunction,
    "Age": data.Age
}])




    pred = int(diabetes_logreg.predict(values)[0])
    prob = float(diabetes_logreg.predict_proba(values)[0][1])

    return {
        "prediction": pred,
        "probability_diabetes": round(prob, 3)
    }