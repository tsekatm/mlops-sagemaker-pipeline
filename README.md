# MLOps SageMaker Pipeline

End-to-end MLOps pipeline for telecom customer churn prediction, built on AWS SageMaker Pipelines.
Automates the full model lifecycle: preprocessing → training → evaluation → conditional model
registration — triggered by Amazon EventBridge and monitored for data and model drift.

## Architecture

```
                         +------------------+
                         |   EventBridge    |
                         |  (scheduled /    |
                         |   on-demand)     |
                         +--------+---------+
                                  |
                                  v
                         +------------------+
                         | Lambda: Trigger  |
                         | Retraining       |
                         +--------+---------+
                                  |
                                  v
+---------+   +-----------+   +-----------+   +-----------+   +------------+
|   S3    |-->| Preprocess|-->|  Training |-->| Evaluate  |-->| Conditional|
| (raw or |   |   Step    |   |   Step    |   |   Step    |   |   Step     |
| synth.) |   | preproc.  |   | SKLearn   |   | metrics   |   | acc >= 0.80|
+---------+   +-----------+   +-----------+   +-----------+   +-----+------+
                                                              YES   |   NO
                                                         +------+   +-------+
                                                         |Regist|   | Skip  |
                                                         |Model |   | Reg.  |
                                                         +--+---+   +-------+
                                                            |
                                                            v
                                                   +-----------------+
                                                   |  Model Monitor  |
                                                   |  KS test (data) |
                                                   |  dist. (model)  |
                                                   |  CloudWatch SNS |
                                                   +-----------------+
```

## Tech Stack

| Component           | Technology                                      |
|---------------------|-------------------------------------------------|
| ML Pipeline         | SageMaker Pipelines SDK                         |
| Model Registry      | SageMaker Model Registry                        |
| Trigger             | Amazon EventBridge + AWS Lambda                 |
| Monitoring          | KS / chi-squared drift detection + CloudWatch   |
| Storage             | Amazon S3                                       |
| IaC                 | Terraform                                       |
| Language            | Python 3.9+                                     |
| ML Libraries        | scikit-learn, pandas, numpy, scipy              |

## Project Structure

```
.
├── pipeline/
│   ├── pipeline.py       # SageMaker Pipeline definition (5 steps)
│   ├── preprocess.py     # Data prep: synthetic generation → encode → scale → split
│   └── evaluate.py       # Loads model artifact, computes accuracy/ROC-AUC, writes JSON
├── src/
│   ├── trigger_retraining.py  # Lambda: EventBridge → start pipeline execution
│   └── monitor.py             # KS + chi-squared drift detection, SNS alert, CloudWatch
├── tests/
│   ├── test_preprocess.py     # 10 unit tests for preprocess module
│   ├── test_monitor.py        # 8 unit tests for monitoring module
│   └── test_trigger_retraining.py  # 6 unit tests for Lambda trigger
├── terraform/
│   ├── main.tf           # SageMaker, EventBridge, Lambda, IAM, S3
│   └── variables.tf
├── config/
│   └── pipeline_config.json  # Thresholds, instance types, pipeline name
└── requirements.txt
```

## Pipeline Steps

### Step 1 — Preprocess (`pipeline/preprocess.py`)
- Loads CSV from S3 if available; falls back to generating 8,000-row synthetic telecom churn data
- Label-encodes all categorical features (contract type, internet service, payment method, etc.)
- Fits `StandardScaler` on training set only, applies to test set
- Saves `train.csv` and `test.csv` in SageMaker Processing output format (target first, no header)

### Step 2 — Train
- Runs SKLearn estimator via SageMaker Training
- Parameterised instance type (`ml.m5.xlarge` default, overridable at execution time)

### Step 3 — Evaluate (`pipeline/evaluate.py`)
- Loads `model.tar.gz` from Training output (supports both `joblib` and Keras formats)
- Computes accuracy, precision, recall, F1, and ROC-AUC
- Writes `evaluation.json` for the ConditionalStep to read

### Step 4 — Conditional Registration
- Registers model in SageMaker Model Registry **only if** ROC-AUC ≥ accuracy threshold (default 0.80)
- Sets approval status to `PendingManualApproval` for human review gate

### Step 5 — Monitor (`src/monitor.py`)
- **Data drift**: Kolmogorov-Smirnov test on numeric features, chi-squared on categoricals
- **Model drift**: prediction distribution shift (>15 pp from expected 0.37 churn rate) + accuracy degradation check
- Publishes alerts to SNS and emits custom metrics to CloudWatch

## Getting Started

### Prerequisites

```bash
pip install -r requirements.txt
```

### Run tests locally

```bash
python -m pytest tests/ -v
# Expected: 24 passed
```

### Deploy infrastructure

```bash
cd terraform
terraform init
terraform plan -var="aws_profile=Tebogo-personal"
terraform apply
```

### Start a pipeline execution

```bash
# Via Lambda trigger (EventBridge)
aws lambda invoke \
  --function-name telecom-churn-trigger-retraining \
  --payload '{"pipeline_parameters": {"accuracy_threshold": 0.82}}' \
  response.json

# Or directly via Python
python pipeline/pipeline.py
```

### Run monitoring standalone

```bash
python src/monitor.py
```

## Pipeline Parameters

All parameters are overridable at execution time:

| Parameter               | Default           | Description                        |
|-------------------------|-------------------|------------------------------------|
| `InputDataUri`          | S3 raw data path  | Override to point at new data      |
| `TrainingInstanceType`  | `ml.m5.xlarge`    | SageMaker training instance        |
| `ProcessingInstanceType`| `ml.m5.large`     | SageMaker processing instance      |
| `AccuracyThreshold`     | `0.80`            | Minimum ROC-AUC to register model  |

## Test Results

```
tests/test_preprocess.py     10 passed
tests/test_monitor.py         8 passed
tests/test_trigger_retraining.py  6 passed
─────────────────────────────────────────
Total                        24 passed
```

## AWS Resources (Terraform)

- **S3 bucket** — raw data, processed artifacts, model outputs
- **SageMaker Pipeline** — `telecom-churn-pipeline`
- **SageMaker Model Package Group** — `TelecomChurnModels`
- **Lambda function** — `telecom-churn-trigger-retraining` (Python 3.11)
- **EventBridge rule** — daily schedule + on-demand invocation
- **IAM roles** — least-privilege execution roles for Lambda and SageMaker
- **SNS topic** — drift alerts
- **CloudWatch** — custom `MLOps/ModelMonitoring` namespace

## Author

**Tebogo Tseka** — Cloud Solutions Architect & ML Engineer  
[github.com/tsekatm](https://github.com/tsekatm)
