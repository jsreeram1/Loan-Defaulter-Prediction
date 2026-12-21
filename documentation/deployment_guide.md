# Production Deployment & Operations Guide

## 1. Environment & Prerequisites
* **Python Version:** Python 3.10 or higher
* **Core Dependencies:** `numpy`, `pandas`, `scikit-learn>=1.3.0`, `joblib>=1.3.0` (listed in `requirements.txt`)
* **Serialized Model Artifact:** `models/final_optimized_model.joblib` (self-contained end-to-end `Pipeline` accepting raw input columns)

---

## 2. Local Setup & Reproducible Training
1. **Clone Repository & Create Virtual Environment:**
   ```bash
   git clone <your-repository-url>
   cd loan-defaulter-prediction
   python -m venv venv
   source venv/bin/activate        # On Windows: venv\Scripts\activate
   pip install -r requirements.txt
   ```
2. **Execute End-to-End Training & Optimization:**
   ```bash
   python main.py
   ```
   This regenerates `models/final_optimized_model.joblib`, `models/final_model_metadata.json`, and all validation reports in `reports/`.

---

## 3. Batch & Real-Time Scoring Integration

### Option A: Python Batch Scoring Snippet
```python
import json
import joblib
import pandas as pd

# Load serialized pipeline and optimal threshold
pipeline = joblib.load("models/final_optimized_model.joblib")
with open("models/final_model_metadata.json", "r", encoding="utf-8") as f:
    metadata = json.load(f)

threshold = metadata["optimal_decision_threshold"]  # 0.49

# Score new raw applications (no manual preprocessing needed)
new_applicants = pd.read_csv("data/new_applications.csv")
default_probs = pipeline.predict_proba(new_applicants)[:, 1]
predictions = (default_probs >= threshold).astype(int)

new_applicants["default_probability"] = default_probs.round(4)
new_applicants["predicted_default"] = predictions
```

### Option B: FastAPI Microservice Wrapper (`app.py`)
To expose the model as a REST API, install `fastapi` and `uvicorn` and wrap the pipeline:
```python
import json
import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel

app = FastAPI(title="Loan Default Prediction API", version="1.0.0")
pipeline = joblib.load("models/final_optimized_model.joblib")
with open("models/final_model_metadata.json", "r", encoding="utf-8") as f:
    THRESHOLD = json.load(f)["optimal_decision_threshold"]

class LoanApplication(BaseModel):
    annual_income: float
    employment_status: str
    credit_score: float
    debt_to_income_ratio: float
    number_of_existing_loans: int
    loan_amount_requested: float
    loan_purpose: str

@app.post("/api/v1/predict-default")
def predict_default(application: LoanApplication):
    df_input = pd.DataFrame([application.model_dump()])
    prob = float(pipeline.predict_proba(df_input)[:, 1][0])
    return {
        "default_probability": round(prob, 4),
        "decision_threshold": THRESHOLD,
        "predicted_default": int(prob >= THRESHOLD),
    }
```

---

## 4. Production Monitoring & Maintenance Checklist
* **Data Drift Monitoring:** Track Population Stability Index (PSI) monthly on `credit_score`, `annual_income`, and `loan_to_income_ratio`. Trigger retraining if `PSI > 0.20`.
* **Calibration & Recall Audits:** Compare predicted default probabilities against actual 90-day delinquency outcomes quarterly using **Brier Score** and **Recall** at threshold `0.49`.
* **Schema & Input Guards:** Validate incoming numeric fields (`annual_income > 0`, `0 <= debt_to_income_ratio <= 1`, `number_of_existing_loans >= 0`) at the API gateway before scoring.
