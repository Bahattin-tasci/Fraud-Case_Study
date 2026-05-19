#  Money Transfer Fraud Detection

A machine learning system that detects fraudulent transactions in **real time** on a bank's digital channels (Mobile / Internet Banking).

---

##  Repository Structure

```
fraud-detection/
│
├── fraud.ipynb              # EDA, feature engineering, model training
├── api.py                   # FastAPI-based REST API
│
├── fraud_model.pkl          # Trained model (LightGBM)
├── encoders.pkl             # Label encoders
├── threshold.pkl            # Optimized decision threshold
├── features.pkl             # Model feature list
│
├── data/
│   └── synthetic_data.parquet
│
├── plots/                   # EDA and model output charts
│
├── requirements.txt
└── README.md
```

---

##  Dataset

| Property | Value |
|---|---|
| Number of records | ~850K transactions |
| Date range | September 2022 – September 2024 |
| Target variable | `IsFraudTransaction` (0/1) |
| Fraud rate | ~0.63% (severe class imbalance) |
| Source | Synthetic bank transaction data |

---

##  Feature Engineering

The following features were derived prior to model training:

**Time Features**
- Hour, day of week, month, quarter
- Night-time flag (`is_night`), weekend flag (`is_weekend`)
- Start-of-month / end-of-month flags

**Amount Features**
- Log transformation (`log_amount`)
- Round amount detection (`is_round_amount`)

**Device & IP History**
- `device_usage_count` — Historical usage count of the device
- `account_device_count` — Number of distinct devices linked to the account
- `account_ip_count` — Number of distinct IPs linked to the account

**Velocity Features**
- Transaction count in the last 1 hour (`tx_count_1h`)
- Transaction count and total amount in the last 24 hours
- Previous transaction amount and elapsed time (seconds)
- Deviation from the user's historical average amount

> **Note:** All velocity features are computed using only past transactions (after chronological split) to prevent data leakage.

---

##  Models & Metrics

Three models were compared using a **time-based split** (train / validation / test):

| Model | ROC-AUC | PR-AUC | Precision | Recall | F1 | Threshold |
|---|---|---|---|---|---|---|
| **LightGBM**  | **0.9541** | **0.3705** | 0.0741 | 0.7478 | 0.1349 | 0.5522 |
| XGBoost | 0.9529 | 0.3661 | 0.0696 | 0.7566 | 0.1275 | 0.6326 |
| RandomForest | 0.9391 | 0.1643 | 0.0712 | 0.5833 | 0.1268 | 0.5114 |

**Selected model:** LightGBM (highest PR-AUC)

**Threshold optimization:** The decision threshold was set by averaging the F1-maximizing threshold and a recall-biased threshold (minimum 85% recall). Recall is prioritized because the cost of false negatives (missed fraud) is high.

> Class imbalance is handled with `is_unbalance=True` in LightGBM, `scale_pos_weight` in XGBoost, and `class_weight='balanced'` in RandomForest.

---

##  Installation

```bash
# Clone the repo
git clone https://github.com/<your-username>/fraud-detection.git
cd fraud-detection

# Install dependencies
pip install -r requirements.txt
```

---

##  API Usage

```bash
# Start the API
uvicorn api:app --reload
```

Swagger UI: [http://localhost:8000/docs](http://localhost:8000/docs)

### Endpoints

| Method | Endpoint | Description |
|---|---|---|
| `POST` | `/predict` | Fraud prediction for a transaction |
| `GET` | `/health` | Service health check |

### Example Request

```bash
curl -X POST "http://localhost:8000/predict" \
  -H "Content-Type: application/json" \
  -d '{
    "TransactionType": "Fast",
    "TransactionAmount": 75000.0,
    "TransactionDate": "2024-09-11T15:58:40",
    "HasMobileActivationL1H": 0,
    "HasMobileActivationL8H": 1,
    "DayType": "0",
    "CustomerSegment": "A2",
    "CustomerAge": 35,
    "CustomerTenure": 2.5,
    "CustomerEducation": "High School",
    "CustomerProfession": "Worker",
    "CustomerMaritalStatus": "Married",
    "CustomerGender": "Male",
    "IsFractionalAmount": 0,
    "DeviceOSName": "Android",
    "UniqueIPCount": 2.0
  }'
```

### Example Response

```json
{
  "fraud_probability": 0.7823,
  "is_fraud": true,
  "threshold": 0.5522
}
```

---

##  Notebook Contents (`fraud.ipynb`)

1. Data loading and overview
2. EDA — fraud distribution, hour/day/month-level fraud rates
3. Feature engineering (time, amount, device, velocity)
4. Time-based train/val/test split and leakage checks
5. Label encoding and preprocessing
6. Model training (RandomForest, XGBoost, LightGBM)
7. Threshold optimization
8. Model comparison table
9. Artifact saving (`.pkl` files)
10. API test examples (fraud and legitimate payloads)

---

##  Technology Stack

- **ML:** scikit-learn, XGBoost, LightGBM
- **API:** FastAPI, Uvicorn, Pydantic
- **Data:** pandas, numpy
- **Artifact Management:** joblib

---

##  Notes

- The model was trained on synthetic data; retraining on real bank data is strongly recommended for production use.
- `.pkl` files may be large; use of `git-lfs` is recommended.
- The API handles unknown categorical values gracefully by encoding them as `0` (`safe_encode`) to avoid encoding errors.