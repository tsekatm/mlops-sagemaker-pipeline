"""
SageMaker Pipeline Definition

Defines an end-to-end ML pipeline with the following steps:
  1. ProcessingStep  - Data preparation and feature engineering
  2. TrainingStep    - Model training
  3. EvaluationStep  - Model evaluation and metrics generation
  4. ConditionalStep - Register model only if accuracy exceeds threshold
"""

import json
import os

import boto3
import sagemaker
from sagemaker.estimator import Estimator
from sagemaker.inputs import TrainingInput
from sagemaker.model_metrics import MetricsSource, ModelMetrics
from sagemaker.processing import ProcessingInput, ProcessingOutput, ScriptProcessor
from sagemaker.workflow.condition_step import ConditionStep
from sagemaker.workflow.conditions import ConditionGreaterThanOrEqualTo
from sagemaker.workflow.functions import JsonGet
from sagemaker.workflow.parameters import ParameterFloat, ParameterString
from sagemaker.workflow.pipeline import Pipeline
from sagemaker.workflow.properties import PropertyFile
from sagemaker.workflow.step_collections import RegisterModel
from sagemaker.workflow.steps import ProcessingStep, TrainingStep

# ---------------------------------------------------------------------------
# Load configuration
# ---------------------------------------------------------------------------
CONFIG_PATH = os.path.join(os.path.dirname(__file__), "..", "config", "pipeline_config.json")

with open(CONFIG_PATH, "r") as f:
    config = json.load(f)

PIPELINE_NAME = config["pipeline_name"]
MODEL_PACKAGE_GROUP = config["model_package_group_name"]
ACCURACY_THRESHOLD = config["accuracy_threshold"]

# ---------------------------------------------------------------------------
# SageMaker session setup
# ---------------------------------------------------------------------------
sagemaker_session = sagemaker.Session()
region = sagemaker_session.boto_region_name
role = sagemaker.get_execution_role()
default_bucket = sagemaker_session.default_bucket()
pipeline_output_prefix = f"s3://{default_bucket}/{PIPELINE_NAME}"

# ---------------------------------------------------------------------------
# Pipeline parameters (overridable at execution time)
# ---------------------------------------------------------------------------
input_data_uri = ParameterString(
    name="InputDataUri",
    default_value=f"s3://{default_bucket}/data/raw/",
)

training_instance_type = ParameterString(
    name="TrainingInstanceType",
    default_value=config["training_instance_type"],
)

processing_instance_type = ParameterString(
    name="ProcessingInstanceType",
    default_value=config["processing_instance_type"],
)

accuracy_threshold = ParameterFloat(
    name="AccuracyThreshold",
    default_value=ACCURACY_THRESHOLD,
)


def create_pipeline() -> Pipeline:
    """Build and return the SageMaker Pipeline object."""

    # ------------------------------------------------------------------
    # Step 1: Data Preprocessing (ProcessingStep)
    # ------------------------------------------------------------------
    # TODO: Replace the image URI with your account-specific or managed image
    sklearn_processor = ScriptProcessor(
        image_uri=sagemaker.image_uris.retrieve("sklearn", region, version="1.2-1"),
        role=role,
        instance_type=processing_instance_type,
        instance_count=1,
        command=["python3"],
        sagemaker_session=sagemaker_session,
    )

    processing_step = ProcessingStep(
        name="PreprocessData",
        processor=sklearn_processor,
        inputs=[
            ProcessingInput(source=input_data_uri, destination="/opt/ml/processing/input"),
        ],
        outputs=[
            ProcessingOutput(output_name="train", source="/opt/ml/processing/output/train"),
            ProcessingOutput(output_name="test", source="/opt/ml/processing/output/test"),
        ],
        code=os.path.join(os.path.dirname(__file__), "preprocess.py"),
    )

    # ------------------------------------------------------------------
    # Step 2: Model Training (TrainingStep)
    # ------------------------------------------------------------------
    # TODO: Configure the estimator with your chosen algorithm / custom image
    # TODO: Set hyperparameters appropriate for your model
    estimator = Estimator(
        image_uri=sagemaker.image_uris.retrieve("sklearn", region, version="1.2-1"),
        role=role,
        instance_type=training_instance_type,
        instance_count=1,
        output_path=f"{pipeline_output_prefix}/models",
        sagemaker_session=sagemaker_session,
        hyperparameters={
            # TODO: Add hyperparameters for your model
        },
    )

    training_step = TrainingStep(
        name="TrainModel",
        estimator=estimator,
        inputs={
            "train": TrainingInput(
                s3_data=processing_step.properties.ProcessingOutputConfig.Outputs[
                    "train"
                ].S3Output.S3Uri,
                content_type="text/csv",
            ),
        },
    )

    # ------------------------------------------------------------------
    # Step 3: Model Evaluation (ProcessingStep)
    # ------------------------------------------------------------------
    evaluation_report = PropertyFile(
        name="EvaluationReport",
        output_name="evaluation",
        path="evaluation.json",
    )

    evaluation_step = ProcessingStep(
        name="EvaluateModel",
        processor=sklearn_processor,
        inputs=[
            ProcessingInput(
                source=training_step.properties.ModelArtifacts.S3ModelArtifacts,
                destination="/opt/ml/processing/model",
            ),
            ProcessingInput(
                source=processing_step.properties.ProcessingOutputConfig.Outputs[
                    "test"
                ].S3Output.S3Uri,
                destination="/opt/ml/processing/test",
            ),
        ],
        outputs=[
            ProcessingOutput(
                output_name="evaluation",
                source="/opt/ml/processing/evaluation",
            ),
        ],
        code=os.path.join(os.path.dirname(__file__), "evaluate.py"),
        property_files=[evaluation_report],
    )

    # ------------------------------------------------------------------
    # Step 4: Register Model (conditional)
    # ------------------------------------------------------------------
    model_metrics = ModelMetrics(
        model_statistics=MetricsSource(
            s3_uri="{}/evaluation.json".format(
                evaluation_step.arguments["ProcessingOutputConfig"]["Outputs"][0][
                    "S3Output"
                ]["S3Uri"]
            ),
            content_type="application/json",
        )
    )

    register_step = RegisterModel(
        name="RegisterModel",
        estimator=estimator,
        model_data=training_step.properties.ModelArtifacts.S3ModelArtifacts,
        content_types=["text/csv"],
        response_types=["text/csv"],
        inference_instances=["ml.m5.large"],
        transform_instances=["ml.m5.large"],
        model_package_group_name=MODEL_PACKAGE_GROUP,
        approval_status="PendingManualApproval",
        model_metrics=model_metrics,
    )

    # ------------------------------------------------------------------
    # Step 5: Conditional registration (accuracy >= threshold)
    # ------------------------------------------------------------------
    condition = ConditionGreaterThanOrEqualTo(
        left=JsonGet(
            step_name=evaluation_step.name,
            property_file=evaluation_report,
            json_path="metrics.accuracy.value",
        ),
        right=accuracy_threshold,
    )

    condition_step = ConditionStep(
        name="CheckAccuracy",
        conditions=[condition],
        if_steps=[register_step],
        else_steps=[],  # TODO: Add notification or logging step on failure
    )

    # ------------------------------------------------------------------
    # Assemble pipeline
    # ------------------------------------------------------------------
    pipeline = Pipeline(
        name=PIPELINE_NAME,
        parameters=[
            input_data_uri,
            training_instance_type,
            processing_instance_type,
            accuracy_threshold,
        ],
        steps=[processing_step, training_step, evaluation_step, condition_step],
        sagemaker_session=sagemaker_session,
    )

    return pipeline


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    pipeline = create_pipeline()

    # TODO: Upsert pipeline definition to SageMaker
    pipeline.upsert(role_arn=role)

    # TODO: Optionally start an execution for testing
    # execution = pipeline.start()
    # execution.wait()
    # print(execution.list_steps())

    print(f"Pipeline '{PIPELINE_NAME}' created/updated successfully.")
