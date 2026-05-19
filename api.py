from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import joblib
import numpy as np
import pandas as pd
from datetime import datetime
from typing import Union

# ============================================================
# LOAD ARTIFACTS
# ============================================================

MODEL = joblib.load("fraud_model.pkl")
ENCODERS = joblib.load("encoders.pkl")
THRESHOLD = joblib.load("threshold.pkl")
FEATURES = joblib.load("features.pkl")

app = FastAPI(title="Fraud Detection API", version="1.0")


# ============================================================
# INPUT SCHEMA (FLEXIBLE → STRING OR NUMERIC)
# ============================================================

class TransactionInput(BaseModel):
    TransactionType: Union[str, int, float]
    HasMobileActivationL1H: int = 0
    HasMobileActivationL8H: int = 0
    DayType: Union[str, int, float]
    CustomerSegment: Union[str, int, float]
    CustomerAge: float = 0
    CustomerTenure: float = 0
    CustomerEducation: Union[str, int, float]
    CustomerProfession: Union[str, int, float]
    CustomerMaritalStatus: Union[str, int, float]
    CustomerGender: Union[str, int, float]
    IsFractionalAmount: Union[bool, int] = 0
    TransactionAmount: float
    DeviceOSName: Union[str, int, float]
    UniqueIPCount: float = 0

    # time
    TransactionDate: str = "2024-01-01T00:00:00"

    # engineered inputs
    device_account_count: float = 0
    account_device_count: float = 0
    account_ip_count: float = 0
    tx_count_1h: float = 0
    tx_count_24h: float = 0
    tx_amount_24h: float = 0
    prev_amount: float = 0
    seconds_since_prev_tx: float = -1
    past_avg_amount: float = 0
    amount_vs_past_avg: float = 0


# ============================================================
# SAFE ENCODER
# ============================================================

def safe_encode(col, value):
    enc = ENCODERS.get(col, None)
    if enc is None:
        return value

    value = str(value)
    if value not in enc.classes_:
        return 0
    return enc.transform([value])[0]


# ============================================================
# FEATURE BUILDER
# ============================================================

def build_features(tx: TransactionInput):

    dt = pd.to_datetime(tx.TransactionDate)

    row = {
        "TransactionType": safe_encode("TransactionType", tx.TransactionType),
        "HasMobileActivationL1H": tx.HasMobileActivationL1H,
        "HasMobileActivationL8H": tx.HasMobileActivationL8H,
        "DayType": safe_encode("DayType", tx.DayType),
        "CustomerSegment": safe_encode("CustomerSegment", tx.CustomerSegment),
        "CustomerAge": tx.CustomerAge,
        "CustomerTenure": tx.CustomerTenure,
        "CustomerEducation": safe_encode("CustomerEducation", tx.CustomerEducation),
        "CustomerProfession": safe_encode("CustomerProfession", tx.CustomerProfession),
        "CustomerMaritalStatus": safe_encode("CustomerMaritalStatus", tx.CustomerMaritalStatus),
        "CustomerGender": safe_encode("CustomerGender", tx.CustomerGender),
        "IsFractionalAmount": int(tx.IsFractionalAmount),
        "TransactionAmount": tx.TransactionAmount,
        "DeviceOSName": safe_encode("DeviceOSName", tx.DeviceOSName),
        "UniqueIPCount": tx.UniqueIPCount,

        # time features
        "hour": dt.hour,
        "dayofweek": dt.weekday(),
        "month": dt.month,
        "is_weekend": int(dt.weekday() >= 5),
        "is_night": int(dt.hour < 7),
        "quarter": (dt.month - 1) // 3 + 1,
        "day_of_month": dt.day,
        "is_month_start": int(dt.day <= 3),
        "is_month_end": int(dt.day >= 28),

        # engineered
        "log_amount": np.log1p(tx.TransactionAmount),
        "is_round_amount": int(tx.TransactionAmount % 100 == 0),
        "device_account_count": tx.device_account_count,
        "account_device_count": tx.account_device_count,
        "account_ip_count": tx.account_ip_count,
        "tx_count_1h": tx.tx_count_1h,
        "tx_count_24h": tx.tx_count_24h,
        "tx_amount_24h": tx.tx_amount_24h,
        "prev_amount": tx.prev_amount,
        "seconds_since_prev_tx": tx.seconds_since_prev_tx,
        "past_avg_amount": tx.past_avg_amount,
        "amount_vs_past_avg": tx.amount_vs_past_avg,
    }

    df = pd.DataFrame([row])

    # align exactly to training features
    df = df.reindex(columns=FEATURES, fill_value=0)

    return df


# ============================================================
# RESPONSE
# ============================================================

def predict_score(prob):
    is_fraud = prob >= THRESHOLD
    return {
        "fraud_probability": float(prob),
        "is_fraud": bool(is_fraud),
        "threshold": float(THRESHOLD)
    }


# ============================================================
# ENDPOINT
# ============================================================

@app.post("/predict")
def predict(tx: TransactionInput):

    X = build_features(tx)
    prob = MODEL.predict_proba(X)[0][1]

    return predict_score(prob)


@app.get("/health")
def health():
    return {"status": "ok", "model": "fraud detection running"}