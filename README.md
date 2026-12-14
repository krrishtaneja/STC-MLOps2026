# STC-MLOps2026 Template Repository

**Machine Learning Operations (MLOps) for Industrial Deployment**
5-Day Online Short Term Program, 11 to 15 December 2026
School of Computer Science Engineering & Technology (SCSET), Bennett University, in collaboration with the University of Essex, UK. Technology partner: Airimation Technologies.

All labs and assignments this week build **one project**: predicting milling-machine failure from the
[AI4I 2020 Predictive Maintenance Dataset](https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset)
(UCI Machine Learning Repository, 10,000 machine cycles, target `Machine failure`).

## Today's lab (Day 1): Break the Model

Open the notebook in Google Colab, no installation needed:

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/gtiiitl-ship-it/stc-mlops2026-template/blob/main/notebooks/day1_break_the_model.ipynb)

Or open `notebooks/day1_break_the_model.ipynb` in your own set-up (below).

## Set-up (choose one)

**Option 1: GitHub Codespaces (recommended, nothing to install)**
1. Click **Use this template → Create a new repository** to make your own copy (you need it for the assignments).
2. In your copy, click **Code → Codespaces → Create codespace on main**.
3. Wait for set-up to finish: it installs `requirements.txt` and downloads the dataset automatically.

**Option 2: Your laptop (Python 3.11)**
```bash
git clone <your copy of this repository>
cd <repository folder>
python -m venv .venv
# Windows: .venv\Scripts\activate     macOS / Linux: source .venv/bin/activate
pip install -r requirements.txt
python scripts/get_data.py
```

**Option 3: Google Colab**
Use the Colab button above for the Day 1 lab. For the assignments you will also need Git and DVC, so Option 1 or 2 is better.

**Check that everything works** (post a screenshot of this in the program WhatsApp group):
```bash
python --version
git --version
dvc --version
mlflow --version
python src/validate.py
```

## What is in this repository

| Path | Purpose |
|---|---|
| `notebooks/day1_break_the_model.ipynb` | Day 1 guided lab |
| `scripts/get_data.py` | Downloads the dataset into `data/raw/ai4i2020.csv` |
| `src/validate.py` | Starter data checks (Assignment 1: rebuild with Great Expectations) |
| `src/prepare.py` | Stratified train/test split into `data/processed/` |
| `src/train.py` | Baseline classifier (Assignment 1: add MLflow logging) |
| `params.yaml` | Parameters used by `prepare` and `train` |
| `.devcontainer/` | Codespaces configuration (Python 3.11) |

The dataset is **not** committed to Git on purpose: in Assignment 1 you will version it with DVC (`dvc add data/raw/ai4i2020.csv`).
More starter files (Docker, monitoring stack, sample maintenance documents) will be added later in the week, before the sessions that need them.

## Dataset credit

S. Matzka, "Explainable Artificial Intelligence for Predictive Maintenance Applications", Third International Conference on Artificial Intelligence for Industries (AI4I), 2020.
AI4I 2020 Predictive Maintenance Dataset, UCI Machine Learning Repository, licensed under CC BY 4.0.

## Contact

Program Coordinators: Dr. Gaurav Tripathi (Bennett University) and Dr. Vishal Krishna Singh (University of Essex, UK).
Questions during the program: the program WhatsApp group or the daily Q&A hour.


## Assignment 1 - Reproducible MLOps Pipeline

### Setup

pip install -r requirements.txt

### Download the dataset

python scripts/get_data.py

### Run the pipeline

dvc repro validate
dvc repro
dvc dag

### Corrupted data validation

python src/corrupt.py
python src/validate.py --input data/corrupted.csv

### MLflow Dashboard

mlflow server --backend-store-uri sqlite:///mlflow.db --host 127.0.0.1 --port 5000

Open http://127.0.0.1:5000

### Results

- Model: Random Forest
- Accuracy: 98.15%
- F1 Score: 71.32%
- Recall: 67.65%
- Training records: 8000
- Testing records: 2000
- Validation expectations: 30
- Clean data: All 30 expectations passed
- Corrupted data: 2 expectations failed

The DVC remote is local. Download the original
dataset using the provided script to reproduce
the pipeline on another computer.


---

# Assignment 3 — Serve the Model, Load-Test It and Release a Canary

## Implementation

- FastAPI with Pydantic input validation
- MLflow champion and challenger model registry
- Docker containerized deployment
- Locust performance testing
- Configurable canary traffic routing
- Rollout and rollback plan

## Environment

- OS: Windows
- Python: 3.11.9
- FastAPI: 0.165.2
- Uvicorn: 0.54.0
- Locust: 2.48.0
- Docker: 29.9.3

## API Endpoints

| Endpoint | Purpose |
|---|---|
| GET /health | API health and model information |
| POST /predict | Machine failure prediction |
| GET /docs | Swagger documentation |

Invalid inputs are rejected with HTTP 422.

## Docker Images

- ai4i-api:0.1 — Champion deployment
- ai4i-api:0.2 — Canary deployment

## Load Test Results

Each test was configured to run for two minutes.

| Users | Requests | RPS | Median (ms) | P95 (ms) | P99 (ms) | Error Rate |
|---|---|---|---|---|---|---|
| 10 | 3652 | 30.77 | 11 | 46 | 84 | 0% |
| 50 | 8375 | 70.24 | 400 | 700 | 850 | 0% |
| 100 | 8772 | 73.44 | 1000 | 1300 | 1500 | 0% |

Total requests: 20,799
Failed requests: 0

Throughput approached saturation at higher concurrency,
while response latency increased significantly.

## Champion vs Challenger

| Metric | Champion V3 | Challenger V4 |
|---|---|---|
| Max leaf nodes | 50 | 25 |
| Accuracy | 97.85% | 97.00% |
| Precision | 65.06% | 54.00% |
| Recall | 79.41% | 79.41% |
| F1 Score | 71.52% | 64.29% |

## Canary Deployment Results

Configured traffic: 90% champion, 10% challenger.

| Model | Requests | Observed Traffic |
|---|---|---|
| Champion V3 | 888 | 88.8% |
| Challenger V4 | 112 | 11.2% |

- Total requests: 1000
- Successful requests: 1000
- Failed requests: 0
- Error rate: 0%

The canary routing experiment succeeded.
However, Version 3 remains the recommended champion
because Version 4 has lower precision and F1 score.

## Execution Instructions

Requires the locally registered champion and challenger
models from Assignments 2 and 3.

Start MLflow:

    mlflow server --backend-store-uri sqlite:///mlflow.db --host 127.0.0.1 --port 5000 --allowed-hosts "localhost:*,127.0.0.1:*,host.docker.internal:*"

Build the API image:

    docker build -t ai4i-api:0.2 .

Run the canary container:

    docker run --name ai4i-canary -p 127.0.0.1:8002:8000 -e CANARY_PERCENT=10 ai4i-api:0.2

Execute the canary test:

    python scripts/test_canary.py

## Evidence and Documentation

- [API and Docker evidence](reports/assignment3/)
- [Locust reports and CSV statistics](reports/assignment3/load_tests/)
- [Canary summary](reports/assignment3/canary_summary.json)
- [Individual canary requests](reports/assignment3/canary_requests.csv)
- [Challenger results](reports/assignment3/challenger_results.json)
- [Rollout and rollback plan](ROLLOUT_PLAN.md)

## AI Assistance Declaration

ChatGPT assisted with implementation guidance,
troubleshooting and documentation. All experiments
were executed in the participant's local environment.
