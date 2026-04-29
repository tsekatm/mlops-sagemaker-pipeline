# MLOps SageMaker Pipeline

End-to-end ML pipeline using SageMaker Pipelines SDK: preprocess → train →
evaluate → conditional model registration, with EventBridge-triggered Lambda retraining
and model drift monitoring.

## Scope

- `pipeline/` — Pipeline definition, preprocessing, and evaluation scripts
- `src/trigger_retraining.py` — Lambda handler for EventBridge-triggered retraining
- `src/monitor.py` — Model Monitor drift detection setup
- `config/` — Pipeline configuration (thresholds, instance types)
- `terraform/` — SageMaker, EventBridge, Lambda, and IAM resources

## Data Strategy

No real dataset available. Generate synthetic tabular data in the preprocessing
step itself so the pipeline can run end-to-end without an external data source.

## Workflow

Inherit TBT workflow from parent CLAUDE.md.

{{include:../CLAUDE.md}}
