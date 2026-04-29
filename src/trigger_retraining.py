"""
Lambda Handler: Trigger SageMaker Pipeline Retraining

Invoked by EventBridge (scheduled or on-demand) to start a new
execution of the SageMaker Pipeline. Supports parameter overrides
via the event payload.
"""

import json
import os
from datetime import datetime

import boto3

# ---------------------------------------------------------------------------
# Configuration (set via Lambda environment variables)
# ---------------------------------------------------------------------------
PIPELINE_NAME = os.environ.get("PIPELINE_NAME", "mlops-sagemaker-pipeline")
REGION = os.environ.get("AWS_REGION", "us-east-1")

sagemaker_client = boto3.client("sagemaker", region_name=REGION)


def handler(event: dict, context) -> dict:
    """AWS Lambda entry point.

    Triggered by:
      - EventBridge scheduled rule (cron-based retraining)
      - EventBridge on-demand rule (manual or drift-triggered)
      - Direct invocation for testing

    Args:
        event: EventBridge event or custom payload. Supports optional
               key "pipeline_parameters" to override pipeline defaults.
        context: Lambda context object.

    Returns:
        dict with status and pipeline execution ARN.
    """
    print(f"Received event: {json.dumps(event)}")

    execution_id = f"retrain-{datetime.utcnow().strftime('%Y%m%d-%H%M%S')}"

    # TODO: Build parameter overrides from the event payload
    pipeline_parameters = _build_parameters(event)

    try:
        response = sagemaker_client.start_pipeline_execution(
            PipelineName=PIPELINE_NAME,
            PipelineExecutionDisplayName=execution_id,
            PipelineParameters=pipeline_parameters,
            # TODO: Add ClientRequestToken for idempotency if needed
        )

        execution_arn = response["PipelineExecutionArn"]
        print(f"Pipeline execution started: {execution_arn}")

        return {
            "statusCode": 200,
            "body": json.dumps({
                "message": "Pipeline execution started successfully",
                "execution_arn": execution_arn,
                "execution_id": execution_id,
            }),
        }

    except sagemaker_client.exceptions.ResourceNotFound:
        print(f"Pipeline '{PIPELINE_NAME}' not found")
        return {
            "statusCode": 404,
            "body": json.dumps({"error": f"Pipeline '{PIPELINE_NAME}' not found"}),
        }
    except Exception as e:
        print(f"Error starting pipeline execution: {str(e)}")
        return {
            "statusCode": 500,
            "body": json.dumps({"error": str(e)}),
        }


def _build_parameters(event: dict) -> list:
    """Extract pipeline parameter overrides from the event payload.

    TODO: Map event fields to your pipeline parameters.

    Args:
        event: Lambda event payload.

    Returns:
        List of dicts with Name/Value pairs for SageMaker Pipeline parameters.
    """
    parameters = []

    overrides = event.get("pipeline_parameters", {})

    if "input_data_uri" in overrides:
        parameters.append({
            "Name": "InputDataUri",
            "Value": overrides["input_data_uri"],
        })

    if "training_instance_type" in overrides:
        parameters.append({
            "Name": "TrainingInstanceType",
            "Value": overrides["training_instance_type"],
        })

    if "accuracy_threshold" in overrides:
        parameters.append({
            "Name": "AccuracyThreshold",
            "Value": str(overrides["accuracy_threshold"]),
        })

    # TODO: Add more parameter mappings as needed

    return parameters
