# Fraud Detection Backend

A production-ready FastAPI service that provides real-time and batch fraud detection by
orchestrating two AWS SageMaker ML models: a **Random Forest anomaly detector** and an
**XGBoost classifier**, both trained on the PaySim dataset.

---

## Table of Contents

1. [Architecture Overview](#1-architecture-overview)
2. [Prerequisites](#2-prerequisites)
3. [Quick Start](#3-quick-start)
4. [Environment Variables](#4-environment-variables)
5. [IAM Role Permissions](#5-iam-role-permissions)
6. [ML Model Training & SageMaker Setup](#6-ml-model-training--sagemaker-setup)
   - [PaySim Dataset Download & Preprocessing](#61-paysim-dataset-download--preprocessing)
   - [Random Forest Anomaly Detector Training](#62-random-forest-anomaly-detector-training)
   - [XGBoost Classifier Training](#63-xgboost-classifier-training)
   - [SageMaker Endpoint Deployment](#64-sagemaker-endpoint-deployment)
7. [CSV Feature Order & Encoding Conventions](#7-csv-feature-order--encoding-conventions)
8. [API Reference](#8-api-reference)
9. [Running Tests](#9-running-tests)
10. [Deployment on EC2](#10-deployment-on-ec2)
11. [Docker Deployment](#11-docker-deployment)
12. [Project Structure](#12-project-structure)

---

## 1. Architecture Overview

```
Clients (ReactJS / Bank Systems)
         │  HTTPS
         ▼
    ┌─────────────┐
    │  Nginx :443 │  ← reverse proxy, TLS termination
    └──────┬──────┘
           │ HTTP
           ▼
    ┌──────────────────────────────────────┐
    │  Gunicorn + Uvicorn workers          │
    │  ┌────────────────────────────────┐  │
    │  │  FastAPI App                   │  │
    │  │  CORS · Rate Limiting · Auth   │  │
    │  │  POST /predict                 │  │
    │  │  POST /batch-predict           │  │
    │  │  GET  /health                  │  │
    │  └────────────────────────────────┘  │
    └──────────────────────────────────────┘
           │  asyncio.gather (concurrent)
           ├──────────────────────────────────►  SageMaker: XGBoost Classifier
           └──────────────────────────────────►  SageMaker: Random Forest Anomaly
                                                 (optional) S3 Log Bucket
```

The service validates incoming transaction data with Pydantic v2, builds a 7-field CSV
payload, concurrently invokes both SageMaker endpoints with `asyncio.gather`, then
aggregates the results into a unified `FraudResponse` that includes an actionable
recommendation (`APPROVE / REVIEW / BLOCK / BLOCK_AND_ALERT`).

---

## 2. Prerequisites

| Tool | Minimum version | Notes |
|------|----------------|-------|
| Python | 3.11 | Tested with 3.11.x |
| pip | 23+ | |
| Docker | 24+ | For containerised deployment |
| Docker Compose | v2 | Bundled with Docker Desktop |
| AWS CLI | 2.x | Only needed for SageMaker setup |
| boto3 | 1.35+ | Installed via `requirements.txt` |

AWS credentials with `sagemaker:InvokeEndpoint` are required at runtime.  
For local development you can use dummy values and mock the SageMaker calls in tests.

---

## 3. Quick Start

### 3.1 Local Development (manual)

```bash
# 1. Clone the repository
git clone <your-repo-url>
cd "fraud-detection-backend"

# 2. Create and activate a virtual environment
python -m venv .venv
# Linux / macOS
source .venv/bin/activate
# Windows PowerShell
.venv\Scripts\Activate.ps1

# 3. Install dependencies
pip install -r requirements.txt

# 4. Configure environment variables
cp .env.template .env
# Edit .env and fill in real values (see Section 4)

# 5. Start the development server
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

The API will be available at `http://localhost:8000`.  
Interactive API docs: `http://localhost:8000/docs`

### 3.2 Local Development (Docker Compose)

```bash
cp .env.template .env
# Edit .env with real values

docker compose up --build
```

The API starts on `http://localhost:8000`.

---

## 4. Environment Variables

Copy `.env.template` to `.env` and set every value before running the service.

| Variable | Required | Default | Description |
|---|---|---|---|
| `AWS_REGION` | ✅ | — | AWS region of the SageMaker endpoints (e.g. `us-east-1`) |
| `CLASSIFIER_ENDPOINT` | ✅ | — | Name of the XGBoost SageMaker endpoint |
| `ANOMALY_ENDPOINT` | ✅ | — | Name of the Random Forest SageMaker endpoint |
| `API_KEY` | ✅ | — | Secret key clients supply in the `X-API-Key` header |
| `ALLOWED_ORIGINS` | ❌ | `http://localhost:3000` | Comma-separated CORS origins |
| `ANOMALY_HIGH_THRESHOLD` | ❌ | `0.6` | Anomaly score cutoff for "high anomaly" signal |
| `S3_LOG_BUCKET` | ❌ | _(disabled)_ | S3 bucket name for async request/response logging |
| `JWT_SECRET` | ❌ | _(disabled)_ | Enables JWT auth when set |
| `JWT_ISSUER` | ❌ | _(disabled)_ | Expected `iss` claim in JWT tokens |

If any required variable is missing at startup the API logs the missing variable name and
exits with status code 1.

---

## 5. IAM Role Permissions

The EC2 instance running this service must have an IAM role attached with the following
permissions.

### 5.1 Required Permission — SageMaker Invocation

The role needs `sagemaker:InvokeEndpoint` on **both** SageMaker endpoint ARNs:

```json
{
  "Version": "2012-10-17",
  "Statement": [
    {
      "Sid": "AllowSageMakerInvoke",
      "Effect": "Allow",
      "Action": "sagemaker:InvokeEndpoint",
      "Resource": [
        "arn:aws:sagemaker:<REGION>:<ACCOUNT_ID>:endpoint/<CLASSIFIER_ENDPOINT>",
        "arn:aws:sagemaker:<REGION>:<ACCOUNT_ID>:endpoint/<ANOMALY_ENDPOINT>"
      ]
    }
  ]
}
```

Replace `<REGION>`, `<ACCOUNT_ID>`, `<CLASSIFIER_ENDPOINT>`, and `<ANOMALY_ENDPOINT>`
with your actual values.

### 5.2 Optional Permission — S3 Request Logging

If `S3_LOG_BUCKET` is set, the role also needs `s3:PutObject` on that bucket:

```json
{
  "Sid": "AllowS3LogWrite",
  "Effect": "Allow",
  "Action": "s3:PutObject",
  "Resource": "arn:aws:s3:::<S3_LOG_BUCKET>/logs/*"
}
```

### 5.3 Attaching the Role

```bash
# Create the role (trust policy must allow ec2.amazonaws.com to assume it)
aws iam create-role \
  --role-name fraud-detection-ec2-role \
  --assume-role-policy-document file://trust-policy.json

# Attach the inline policy
aws iam put-role-policy \
  --role-name fraud-detection-ec2-role \
  --policy-name FraudDetectionPolicy \
  --policy-document file://fraud-detection-policy.json

# Attach the role to your EC2 instance
aws ec2 associate-iam-instance-profile \
  --instance-id <INSTANCE_ID> \
  --iam-instance-profile Name=fraud-detection-ec2-role
```

---

## 6. ML Model Training & SageMaker Setup

### 6.1 PaySim Dataset Download & Preprocessing

**Step 1 — Download the dataset**

The PaySim synthetic financial dataset is available on Kaggle:
<https://www.kaggle.com/datasets/ealaxi/paysim1>

```bash
# Install the Kaggle CLI
pip install kaggle

# Authenticate (place kaggle.json in ~/.kaggle/)
kaggle datasets download -d ealaxi/paysim1
unzip paysim1.zip -d data/
```

The raw file is `PS_20174392719_1491204439457_log.csv` (~470 MB, ~6.3 M rows).

**Step 2 — Explore the raw schema**

| Raw column | Description |
|---|---|
| `step` | Time step (1 hour increments) |
| `type` | Transaction category |
| `amount` | Transaction amount |
| `nameOrig` | Originator account ID |
| `oldbalanceOrg` | Originator balance before transaction |
| `newbalanceOrig` | Originator balance after transaction |
| `nameDest` | Destination account ID |
| `oldbalanceDest` | Destination balance before transaction |
| `newbalanceDest` | Destination balance after transaction |
| `isFraud` | Ground-truth fraud label (0 or 1) |
| `isFlaggedFraud` | Automatically flagged by PaySim |

**Step 3 — Preprocess into the model feature format**

```python
import pandas as pd

# Load raw dataset
df = pd.read_csv("data/PS_20174392719_1491204439457_log.csv")

# Encode transaction type as integer
TYPE_ENCODING = {
    "CASH_IN": 0,
    "CASH_OUT": 1,
    "DEBIT": 2,
    "PAYMENT": 3,
    "TRANSFER": 4,
}
df["type_encoded"] = df["type"].map(TYPE_ENCODING)

# Select only the 7 model features (exact order matters — see Section 7)
FEATURE_COLS = [
    "step",
    "type_encoded",
    "amount",
    "oldbalanceOrg",
    "newbalanceOrig",
    "oldbalanceDest",
    "newbalanceDest",
]
label_col = "isFraud"

X = df[FEATURE_COLS]
y = df[label_col]

# Drop any rows with NaN values (rare but possible)
mask = X.notna().all(axis=1)
X, y = X[mask], y[mask]

# Train/test split (stratified to preserve fraud ratio ~0.13%)
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print(f"Train size: {len(X_train):,}  |  Test size: {len(X_test):,}")
print(f"Fraud rate: {y_train.mean():.4%}")

# Save preprocessed splits for reuse
X_train.to_csv("data/X_train.csv", index=False)
X_test.to_csv("data/X_test.csv", index=False)
y_train.to_csv("data/y_train.csv", index=False)
y_test.to_csv("data/y_test.csv", index=False)
```

---

### 6.2 Random Forest Anomaly Detector Training

The anomaly detector uses scikit-learn's `IsolationForest` to produce an anomaly score
for each transaction, acting as an unsupervised complement to the XGBoost classifier.

```python
# train_anomaly_detector.py
import os
import tarfile

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

# ── Load preprocessed training data ──────────────────────────────────────────
X_train = pd.read_csv("data/X_train.csv")

# Optionally scale features (not mandatory for IsolationForest, but helps)
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_train)

# ── Train IsolationForest ─────────────────────────────────────────────────────
# contamination = approximate fraud rate in PaySim (~0.13%)
model = IsolationForest(
    n_estimators=200,
    max_samples="auto",
    contamination=0.0013,
    random_state=42,
    n_jobs=-1,
)
model.fit(X_scaled)

# ── Evaluate on test set ──────────────────────────────────────────────────────
X_test = pd.read_csv("data/X_test.csv")
X_test_scaled = scaler.transform(X_test)

# decision_function returns higher (less negative) values for normal samples
raw_scores = model.decision_function(X_test_scaled)

# Normalise to [0, 1]: higher score = more anomalous
anomaly_scores = 1 - (raw_scores - raw_scores.min()) / (raw_scores.max() - raw_scores.min())
print(f"Anomaly score range: [{anomaly_scores.min():.4f}, {anomaly_scores.max():.4f}]")

# ── Serialise as SageMaker-compatible artifact ────────────────────────────────
os.makedirs("model_artifacts/anomaly", exist_ok=True)

# Bundle the scaler alongside the model so the inference script can use both
joblib.dump({"model": model, "scaler": scaler}, "model_artifacts/anomaly/model.joblib")

# SageMaker expects a tar.gz archive named model.tar.gz containing the artefacts
with tarfile.open("model_artifacts/anomaly/model.tar.gz", "w:gz") as tar:
    tar.add("model_artifacts/anomaly/model.joblib", arcname="model.joblib")
    # Include the inference script (see below)
    tar.add("inference/anomaly_inference.py", arcname="code/inference.py")

print("Anomaly detector artifact saved: model_artifacts/anomaly/model.tar.gz")
```

**SageMaker inference script (`inference/anomaly_inference.py`)**

```python
# inference/anomaly_inference.py — loaded by SageMaker Python SDK container
import io
import os

import joblib
import numpy as np


def model_fn(model_dir):
    """Load model and scaler from model directory."""
    bundle = joblib.load(os.path.join(model_dir, "model.joblib"))
    return bundle


def input_fn(request_body, content_type):
    """Parse the CSV payload into a numpy array."""
    if content_type != "text/csv":
        raise ValueError(f"Unsupported content type: {content_type}")
    row = [float(x) for x in request_body.strip().split(",")]
    return np.array(row).reshape(1, -1)


def predict_fn(data, model_bundle):
    """Return normalised anomaly score in [0, 1]."""
    model = model_bundle["model"]
    scaler = model_bundle["scaler"]
    scaled = scaler.transform(data)
    raw_score = model.decision_function(scaled)[0]
    # Map decision score to [0,1] using a sigmoid-like transform
    # Higher value = more anomalous
    score = 1.0 / (1.0 + np.exp(raw_score * 5))
    return score


def output_fn(prediction, accept):
    """Return the anomaly score as plain text."""
    return str(round(float(prediction), 6)), "text/plain"
```

---

### 6.3 XGBoost Classifier Training

```python
# train_xgboost_classifier.py
import os
import tarfile

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import classification_report, roc_auc_score

# ── Load preprocessed splits ─────────────────────────────────────────────────
X_train = pd.read_csv("data/X_train.csv")
X_test  = pd.read_csv("data/X_test.csv")
y_train = pd.read_csv("data/y_train.csv").squeeze()
y_test  = pd.read_csv("data/y_test.csv").squeeze()

# ── Compute scale_pos_weight to handle class imbalance ───────────────────────
# PaySim has ~0.13% fraud → weight ≈ 770
neg_count = (y_train == 0).sum()
pos_count = (y_train == 1).sum()
scale_pos_weight = neg_count / pos_count
print(f"scale_pos_weight: {scale_pos_weight:.2f}")

# ── Train XGBoost classifier ─────────────────────────────────────────────────
model = xgb.XGBClassifier(
    n_estimators=300,
    max_depth=6,
    learning_rate=0.1,
    subsample=0.8,
    colsample_bytree=0.8,
    scale_pos_weight=scale_pos_weight,
    use_label_encoder=False,
    eval_metric="aucpr",
    random_state=42,
    n_jobs=-1,
)

model.fit(
    X_train,
    y_train,
    eval_set=[(X_test, y_test)],
    verbose=50,
)

# ── Evaluate ──────────────────────────────────────────────────────────────────
y_prob = model.predict_proba(X_test)[:, 1]
y_pred = (y_prob >= 0.5).astype(int)

print(classification_report(y_test, y_pred, target_names=["Legit", "Fraud"]))
print(f"ROC-AUC: {roc_auc_score(y_test, y_prob):.4f}")

# ── Serialise as SageMaker-compatible artifact ────────────────────────────────
os.makedirs("model_artifacts/classifier", exist_ok=True)

# Save in XGBoost's native binary format
model.save_model("model_artifacts/classifier/xgboost-model")

# SageMaker built-in XGBoost container expects the model file to be named
# "xgboost-model" inside model.tar.gz
with tarfile.open("model_artifacts/classifier/model.tar.gz", "w:gz") as tar:
    tar.add(
        "model_artifacts/classifier/xgboost-model",
        arcname="xgboost-model",
    )

print("XGBoost classifier artifact saved: model_artifacts/classifier/model.tar.gz")
```

**SageMaker inference script (`inference/classifier_inference.py`)**

When using the SageMaker built-in XGBoost container the model is loaded automatically.
If you bring your own container, add this script:

```python
# inference/classifier_inference.py
import io
import os

import numpy as np
import xgboost as xgb


def model_fn(model_dir):
    model = xgb.XGBClassifier()
    model.load_model(os.path.join(model_dir, "xgboost-model"))
    return model


def input_fn(request_body, content_type):
    if content_type != "text/csv":
        raise ValueError(f"Unsupported content type: {content_type}")
    row = [float(x) for x in request_body.strip().split(",")]
    return np.array(row).reshape(1, -1)


def predict_fn(data, model):
    probability = float(model.predict_proba(data)[0][1])
    label = int(probability >= 0.5)
    return {"probability": probability, "label": label}


def output_fn(prediction, accept):
    # Return as JSON string; FastAPI parses this from the SageMaker response body
    import json
    return json.dumps(prediction), "application/json"
```

---

### 6.4 SageMaker Endpoint Deployment

Use the following boto3 steps to upload both model artifacts to S3, register them with
SageMaker, and create the endpoints.

**Prerequisites**

```bash
pip install boto3 sagemaker
```

**Step 1 — Upload model artifacts to S3**

```python
import boto3

REGION          = "us-east-1"        # match AWS_REGION in .env
BUCKET          = "my-ml-artifacts"  # your S3 bucket
PREFIX          = "fraud-detection"

s3 = boto3.client("s3", region_name=REGION)

# Upload anomaly detector artifact
s3.upload_file(
    "model_artifacts/anomaly/model.tar.gz",
    BUCKET,
    f"{PREFIX}/anomaly/model.tar.gz",
)
anomaly_model_url = f"s3://{BUCKET}/{PREFIX}/anomaly/model.tar.gz"

# Upload XGBoost classifier artifact
s3.upload_file(
    "model_artifacts/classifier/model.tar.gz",
    BUCKET,
    f"{PREFIX}/classifier/model.tar.gz",
)
classifier_model_url = f"s3://{BUCKET}/{PREFIX}/classifier/model.tar.gz"

print("Artifacts uploaded.")
```

**Step 2 — Create SageMaker model objects**

```python
import boto3

REGION          = "us-east-1"
ACCOUNT_ID      = boto3.client("sts").get_caller_identity()["Account"]
EXECUTION_ROLE  = f"arn:aws:iam::{ACCOUNT_ID}:role/SageMakerExecutionRole"

sm = boto3.client("sagemaker", region_name=REGION)

# ── Anomaly detector (scikit-learn container) ─────────────────────────────────
SKLEARN_IMAGE = (
    f"683313688378.dkr.ecr.{REGION}.amazonaws.com/"
    "sagemaker-scikit-learn:1.2-1-cpu-py3"
)
sm.create_model(
    ModelName="fraud-anomaly-model",
    PrimaryContainer={
        "Image": SKLEARN_IMAGE,
        "ModelDataUrl": anomaly_model_url,
        "Environment": {
            "SAGEMAKER_PROGRAM": "inference.py",
            "SAGEMAKER_SUBMIT_DIRECTORY": anomaly_model_url,
        },
    },
    ExecutionRoleArn=EXECUTION_ROLE,
)

# ── XGBoost classifier (built-in XGBoost container) ──────────────────────────
XGBOOST_IMAGE = (
    f"683313688378.dkr.ecr.{REGION}.amazonaws.com/"
    "sagemaker-xgboost:1.7-1"
)
sm.create_model(
    ModelName="fraud-classifier-model",
    PrimaryContainer={
        "Image": XGBOOST_IMAGE,
        "ModelDataUrl": classifier_model_url,
    },
    ExecutionRoleArn=EXECUTION_ROLE,
)

print("SageMaker model objects created.")
```

**Step 3 — Create endpoint configurations**

Recommended instance type: `ml.m5.large` (2 vCPU / 8 GB RAM) for low-latency
real-time inference at moderate traffic. Scale up to `ml.m5.xlarge` for higher
throughput or `ml.g4dn.xlarge` for GPU-accelerated inference.

```python
# Anomaly detector endpoint config
sm.create_endpoint_config(
    EndpointConfigName="fraud-anomaly-endpoint-config",
    ProductionVariants=[
        {
            "VariantName":    "AllTraffic",
            "ModelName":      "fraud-anomaly-model",
            "InstanceType":   "ml.m5.large",
            "InitialInstanceCount": 1,
        }
    ],
)

# Classifier endpoint config
sm.create_endpoint_config(
    EndpointConfigName="fraud-classifier-endpoint-config",
    ProductionVariants=[
        {
            "VariantName":    "AllTraffic",
            "ModelName":      "fraud-classifier-model",
            "InstanceType":   "ml.m5.large",
            "InitialInstanceCount": 1,
        }
    ],
)

print("Endpoint configurations created.")
```

**Step 4 — Create the endpoints**

```python
sm.create_endpoint(
    EndpointName="fraud-anomaly-endpoint",
    EndpointConfigName="fraud-anomaly-endpoint-config",
)
sm.create_endpoint(
    EndpointName="fraud-classifier-endpoint",
    EndpointConfigName="fraud-classifier-endpoint-config",
)

# Wait for both endpoints to be InService (typically 5–10 minutes)
waiter = sm.get_waiter("endpoint_in_service")
waiter.wait(EndpointName="fraud-anomaly-endpoint")
waiter.wait(EndpointName="fraud-classifier-endpoint")

print("Both endpoints are InService.")
```

**Step 5 — Test endpoint invocation with boto3**

```python
import boto3

REGION = "us-east-1"
runtime = boto3.client("sagemaker-runtime", region_name=REGION)

# Sample CSV payload: step=1, type=TRANSFER(4), amount=181.0, balances...
sample_csv = "1,4,181.0,181.0,0.0,0.0,0.0"

# Test anomaly detector
response = runtime.invoke_endpoint(
    EndpointName="fraud-anomaly-endpoint",
    ContentType="text/csv",
    Body=sample_csv,
)
anomaly_score = float(response["Body"].read())
print(f"Anomaly score: {anomaly_score}")

# Test classifier
response = runtime.invoke_endpoint(
    EndpointName="fraud-classifier-endpoint",
    ContentType="text/csv",
    Body=sample_csv,
)
import json
classifier_result = json.loads(response["Body"].read())
print(f"Fraud probability: {classifier_result['probability']}")
print(f"Classifier label:  {classifier_result['label']}")
```

Set `CLASSIFIER_ENDPOINT=fraud-classifier-endpoint` and
`ANOMALY_ENDPOINT=fraud-anomaly-endpoint` in your `.env` file to connect the
FastAPI service to these endpoints.

---

## 7. CSV Feature Order & Encoding Conventions

All SageMaker payloads are single-line CSV strings with **no header row**.  
This format is produced by `app/payload_builder.py` and must be reproduced exactly when
invoking the endpoints directly or when uploading batch CSV files.

### 7.1 Field Order

| Position | Field name | Python type | Constraint |
|---|---|---|---|
| 0 | `step` | `int` | ≥ 1 |
| 1 | `type_encoded` | `int` | 0–4 (see table below) |
| 2 | `amount` | `float` | > 0 |
| 3 | `oldbalanceOrg` | `float` | ≥ 0 |
| 4 | `newbalanceOrig` | `float` | ≥ 0 |
| 5 | `oldbalanceDest` | `float` | ≥ 0 |
| 6 | `newbalanceDest` | `float` | ≥ 0 |

### 7.2 Transaction Type Encoding

| Transaction type | Integer code |
|---|---|
| `CASH_IN` | `0` |
| `CASH_OUT` | `1` |
| `DEBIT` | `2` |
| `PAYMENT` | `3` |
| `TRANSFER` | `4` |

### 7.3 Example Payloads

```
# TRANSFER of 181.0 from an account with 181.0 balance:
1,4,181.0,181.0,0.0,0.0,0.0

# CASH_OUT of 500.0:
3,1,500.0,1200.0,700.0,0.0,500.0

# PAYMENT of 50.0:
10,3,50.0,200.0,150.0,0.0,0.0
```

### 7.4 Batch CSV Format

For `/batch-predict` the uploaded CSV file uses the **same 7-column order, no header**:

```csv
1,4,181.0,181.0,0.0,0.0,0.0
3,1,500.0,1200.0,700.0,0.0,500.0
10,3,50.0,200.0,150.0,0.0,0.0
```

---

## 8. API Reference

All protected endpoints require the `X-API-Key` header.

### 8.1 Authentication

```
X-API-Key: <your API_KEY value>
```

Missing or invalid key → HTTP 401.

### 8.2 GET /health

Health check — no authentication required.

```bash
curl http://localhost:8000/health
```

Response:

```json
{"status": "ok", "service": "fraud-detection-backend"}
```

### 8.3 POST /predict

Submit a single transaction for fraud evaluation.

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -H "X-API-Key: change-me-to-a-strong-random-secret" \
  -d '{
    "step": 1,
    "type": "TRANSFER",
    "amount": 181.0,
    "oldbalanceOrg": 181.0,
    "newbalanceOrig": 0.0,
    "oldbalanceDest": 0.0,
    "newbalanceDest": 0.0
  }'
```

Successful response (HTTP 200):

```json
{
  "is_fraud": true,
  "fraud_probability": 0.9123,
  "anomaly_score": 0.7654,
  "risk_level": "HIGH",
  "recommendation": "BLOCK_AND_ALERT",
  "classifier_label": 1,
  "transaction_id": "f47ac10b-58cc-4372-a567-0e02b2c3d479",
  "timestamp": "2024-06-15T10:30:00.123456Z"
}
```

**Recommendation decision matrix:**

| `fraud_probability` | Anomaly signal | `recommendation` |
|---|---|---|
| ≥ 0.7 (HIGH) | ≥ 0.6 (high) | `BLOCK_AND_ALERT` |
| ≥ 0.7 (HIGH) | < 0.6 (normal) | `BLOCK` |
| [0.4, 0.7) (MEDIUM) | ≥ 0.6 (high) | `BLOCK` |
| [0.4, 0.7) (MEDIUM) | < 0.6 (normal) | `REVIEW` |
| < 0.4 (LOW) | ≥ 0.6 (high) | `REVIEW` |
| < 0.4 (LOW) | < 0.6 (normal) | `APPROVE` |

The anomaly threshold (default 0.6) is configurable via `ANOMALY_HIGH_THRESHOLD`.

### 8.4 POST /batch-predict

Submit a CSV file containing multiple transactions.

```bash
curl -X POST http://localhost:8000/batch-predict \
  -H "X-API-Key: change-me-to-a-strong-random-secret" \
  -F "file=@transactions.csv"
```

- File must be `multipart/form-data`, CSV format (no header), max **10 MB**.
- Returns a JSON array. Valid rows produce `FraudResponse` objects; invalid rows
  produce `{"row": <index>, "error": "<detail>"}` entries.
- Rate limit: 10 requests/minute per IP.

### 8.5 Error Response Schema

All error responses share this structure:

```json
{
  "error": "Description of the problem",
  "status_code": 422,
  "timestamp": "2024-06-15T10:30:00.123456+00:00"
}
```

| Condition | HTTP status |
|---|---|
| Missing/invalid API key | 401 |
| Pydantic validation failure | 422 |
| Rate limit exceeded | 429 |
| SageMaker endpoint unavailable | 502 |
| SageMaker invocation timeout | 504 |
| Unhandled exception | 500 |

---

## 9. Running Tests

The full test suite runs without live AWS credentials or network access.

```bash
# Install test dependencies (already in requirements.txt)
pip install -r requirements.txt

# Run all tests
pytest tests/ -v

# Run only unit tests
pytest tests/unit/ -v

# Run only integration tests
pytest tests/integration/ -v

# Run only property-based tests (hypothesis)
pytest tests/ -v -m hypothesis

# Run with coverage report
pytest tests/ --cov=app --cov-report=term-missing

# Run a specific test file
pytest tests/unit/test_payload_builder.py -v
```

Coverage targets:

| Module | Target |
|---|---|
| `app/payload_builder.py` | 100% line coverage |
| `app/response_aggregator.py` | 100% line coverage |
| `app/auth.py` | 100% line coverage |
| `app/models.py` | 100% line coverage |
| `/predict` handler | ≥ 90% branch coverage |
| `/batch-predict` handler | ≥ 90% branch coverage |
| Overall | ≥ 85% line coverage |

---

## 10. Deployment on EC2

### 10.1 Provision the Instance

1. Launch an EC2 instance (recommend `t3.small` or larger, Amazon Linux 2023 / Ubuntu 22.04).
2. Attach the IAM role created in [Section 5](#5-iam-role-permissions).
3. Open inbound ports: **80** (HTTP redirect) and **443** (HTTPS) in the security group.

### 10.2 Install Dependencies

```bash
sudo apt update && sudo apt install -y python3.11 python3.11-venv nginx certbot python3-certbot-nginx

# Install application
sudo mkdir -p /opt/fraud-detection-backend
sudo chown $USER:$USER /opt/fraud-detection-backend
git clone <your-repo-url> /opt/fraud-detection-backend
cd /opt/fraud-detection-backend

python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 10.3 Configure Environment

```bash
cp .env.template /opt/fraud-detection-backend/.env
# Edit /opt/fraud-detection-backend/.env with production values
sudo chmod 600 /opt/fraud-detection-backend/.env
```

### 10.4 Install the systemd Service

```bash
sudo cp deploy/fastapi.service /etc/systemd/system/fastapi.service

# Edit WorkingDirectory and ExecStart paths if your install path differs
# Default: WorkingDirectory=/opt/fraud-detection-backend

sudo systemctl daemon-reload
sudo systemctl enable fastapi
sudo systemctl start fastapi
sudo systemctl status fastapi
```

The service starts automatically on reboot and restarts on failure (5 s delay).

Check logs:

```bash
sudo journalctl -u fastapi -f
```

### 10.5 Configure Nginx

```bash
sudo cp deploy/nginx.conf /etc/nginx/sites-available/fraud-detection
sudo ln -s /etc/nginx/sites-available/fraud-detection /etc/nginx/sites-enabled/
sudo rm -f /etc/nginx/sites-enabled/default

# Obtain a TLS certificate (replace example.com with your domain)
sudo certbot --nginx -d example.com

# Test config and reload
sudo nginx -t && sudo systemctl reload nginx
```

The Nginx configuration:
- Redirects all HTTP (port 80) traffic to HTTPS.
- Reverse-proxies HTTPS (port 443) to `127.0.0.1:8000`.
- Enforces a 11 MB upload size limit (to accommodate the 10 MB batch CSV limit plus headers).
- Sets proxy timeouts: connect 10 s, read 30 s.
- Enables gzip compression for `application/json` responses.

### 10.6 Verify Deployment

```bash
# Health check
curl https://example.com/health

# Single prediction
curl -X POST https://example.com/predict \
  -H "Content-Type: application/json" \
  -H "X-API-Key: <your-api-key>" \
  -d '{"step":1,"type":"TRANSFER","amount":181.0,"oldbalanceOrg":181.0,"newbalanceOrig":0.0,"oldbalanceDest":0.0,"newbalanceDest":0.0}'
```

---

## 11. Docker Deployment

### 11.1 Build and Run with Docker Compose (recommended)

```bash
# Copy and configure environment
cp .env.template .env
# Edit .env with production values

# Build image and start container
docker compose up --build -d

# View logs
docker compose logs -f

# Stop
docker compose down
```

The `docker-compose.yml` mounts the `.env` file at runtime via `env_file`, so no
secrets are baked into the image.

### 11.2 Build and Run with Docker Directly

```bash
# Build the image
docker build -t fraud-detection-backend:latest .

# Run the container
docker run -d \
  --name fraud-detection \
  --env-file .env \
  -p 8000:8000 \
  --restart unless-stopped \
  fraud-detection-backend:latest

# Check logs
docker logs -f fraud-detection

# Health check
curl http://localhost:8000/health
```

### 11.3 Dockerfile Overview

The image is built from `python:3.11-slim`.  Gunicorn is launched with 4 Uvicorn
async workers, binding to `0.0.0.0:8000`:

```
CMD ["gunicorn", "app.main:app", "-w", "4", "-k", "uvicorn.workers.UvicornWorker", "--bind", "0.0.0.0:8000"]
```

Adjust `-w` to match the number of vCPUs on your host (typical formula: `2 × vCPUs + 1`).

### 11.4 Running Behind Nginx on EC2 with Docker

For production, combine Docker with Nginx as a TLS termination proxy:

1. Follow [Section 10.5](#105-configure-nginx) to set up Nginx.
2. In `docker-compose.yml`, change `ports` to `127.0.0.1:8000:8000` so the container
   is only reachable from Nginx (not exposed directly to the internet).
3. Nginx proxies `https://example.com` → `http://127.0.0.1:8000`.

---

## 12. Project Structure

```
fraud-detection-backend/
├── app/
│   ├── main.py                # FastAPI app entry point, middleware, exception handlers
│   ├── config.py              # pydantic-settings: required env var validation
│   ├── models.py              # TransactionInput, FraudResponse, enums
│   ├── payload_builder.py     # CSV payload construction & round-trip parsing
│   ├── response_aggregator.py # Aggregates classifier + anomaly outputs → FraudResponse
│   ├── sagemaker_client.py    # Async boto3 wrapper for SageMaker endpoint invocation
│   ├── auth.py                # API key / JWT auth FastAPI dependency
│   ├── limiter.py             # slowapi rate limiter instance
│   ├── request_logger.py      # Optional async S3 request logging
│   └── routes/
│       ├── health.py          # GET /health
│       ├── predict.py         # POST /predict
│       └── batch_predict.py   # POST /batch-predict
├── tests/
│   ├── conftest.py            # Shared fixtures (mock SageMaker, async client)
│   ├── unit/
│   │   ├── test_payload_builder.py
│   │   ├── test_response_aggregator.py
│   │   ├── test_auth.py
│   │   ├── test_transaction_input.py
│   │   └── test_middleware.py
│   └── integration/
│       ├── test_predict_endpoint.py
│       ├── test_batch_predict.py
│       ├── test_health.py
│       ├── test_rate_limiting.py
│       └── test_error_responses.py
├── deploy/
│   ├── fastapi.service        # systemd unit file
│   └── nginx.conf             # Nginx reverse-proxy + TLS config
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
├── .env.template
├── .gitignore
└── README.md
```

---

## License

This project is proprietary. All rights reserved.
