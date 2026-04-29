###############################################################################
# MLOps SageMaker Pipeline - Terraform Infrastructure
###############################################################################

terraform {
  required_version = ">= 1.5"

  required_providers {
    aws = {
      source  = "hashicorp/aws"
      version = "~> 5.0"
    }
  }

  # TODO: Configure remote backend for state management
  # backend "s3" {
  #   bucket = "your-terraform-state-bucket"
  #   key    = "mlops-pipeline/terraform.tfstate"
  #   region = "us-east-1"
  # }
}

provider "aws" {
  region = var.aws_region

  default_tags {
    tags = {
      Project     = var.project_name
      Environment = var.environment
      ManagedBy   = "terraform"
    }
  }
}

###############################################################################
# S3 Bucket - Pipeline Data and Artifacts
###############################################################################

resource "aws_s3_bucket" "pipeline_data" {
  bucket = "${var.project_name}-${var.environment}-data"

  # TODO: Enable versioning for production
  # versioning {
  #   enabled = true
  # }
}

resource "aws_s3_bucket_server_side_encryption_configuration" "pipeline_data" {
  bucket = aws_s3_bucket.pipeline_data.id

  rule {
    apply_server_side_encryption_by_default {
      sse_algorithm = "aws:kms"
    }
  }
}

resource "aws_s3_bucket_public_access_block" "pipeline_data" {
  bucket = aws_s3_bucket.pipeline_data.id

  block_public_acls       = true
  block_public_policy     = true
  ignore_public_acls      = true
  restrict_public_buckets = true
}

###############################################################################
# IAM Role - SageMaker Pipeline Execution
###############################################################################

resource "aws_iam_role" "sagemaker_execution" {
  name = "${var.project_name}-sagemaker-execution-role"

  assume_role_policy = jsonencode({
    Version = "2012-10-17"
    Statement = [
      {
        Action = "sts:AssumeRole"
        Effect = "Allow"
        Principal = {
          Service = "sagemaker.amazonaws.com"
        }
      }
    ]
  })
}

# TODO: Tighten permissions for production - use least privilege
resource "aws_iam_role_policy" "sagemaker_execution" {
  name = "${var.project_name}-sagemaker-policy"
  role = aws_iam_role.sagemaker_execution.id

  policy = jsonencode({
    Version = "2012-10-17"
    Statement = [
      {
        Effect = "Allow"
        Action = [
          "s3:GetObject",
          "s3:PutObject",
          "s3:ListBucket",
        ]
        Resource = [
          aws_s3_bucket.pipeline_data.arn,
          "${aws_s3_bucket.pipeline_data.arn}/*",
        ]
      },
      {
        Effect = "Allow"
        Action = [
          "sagemaker:CreateModel",
          "sagemaker:CreateEndpoint",
          "sagemaker:CreateEndpointConfig",
          "sagemaker:CreateProcessingJob",
          "sagemaker:CreateTrainingJob",
          "sagemaker:CreateModelPackage",
          "sagemaker:CreateModelPackageGroup",
          "sagemaker:DescribeModelPackage",
          "sagemaker:DescribeModelPackageGroup",
          "sagemaker:ListModelPackages",
        ]
        Resource = "*"
      },
      {
        Effect = "Allow"
        Action = [
          "logs:CreateLogGroup",
          "logs:CreateLogStream",
          "logs:PutLogEvents",
        ]
        Resource = "arn:aws:logs:*:*:*"
      },
      {
        Effect = "Allow"
        Action = [
          "ecr:GetAuthorizationToken",
          "ecr:BatchGetImage",
          "ecr:GetDownloadUrlForLayer",
        ]
        Resource = "*"
      },
    ]
  })
}

###############################################################################
# SageMaker Model Package Group (Model Registry)
###############################################################################

resource "aws_sagemaker_model_package_group" "registry" {
  model_package_group_name        = "${var.project_name}-model-group"
  model_package_group_description = "Model registry for ${var.project_name}"

  # TODO: Add tags for model lineage tracking
}

###############################################################################
# Lambda - Pipeline Retraining Trigger
###############################################################################

resource "aws_iam_role" "lambda_trigger" {
  name = "${var.project_name}-lambda-trigger-role"

  assume_role_policy = jsonencode({
    Version = "2012-10-17"
    Statement = [
      {
        Action = "sts:AssumeRole"
        Effect = "Allow"
        Principal = {
          Service = "lambda.amazonaws.com"
        }
      }
    ]
  })
}

resource "aws_iam_role_policy" "lambda_trigger" {
  name = "${var.project_name}-lambda-trigger-policy"
  role = aws_iam_role.lambda_trigger.id

  policy = jsonencode({
    Version = "2012-10-17"
    Statement = [
      {
        Effect = "Allow"
        Action = [
          "sagemaker:StartPipelineExecution",
          "sagemaker:DescribePipeline",
        ]
        Resource = "*"
        # TODO: Restrict to specific pipeline ARN
      },
      {
        Effect = "Allow"
        Action = [
          "logs:CreateLogGroup",
          "logs:CreateLogStream",
          "logs:PutLogEvents",
        ]
        Resource = "arn:aws:logs:*:*:*"
      },
    ]
  })
}

# TODO: Package Lambda code and upload to S3 or use a local archive
resource "aws_lambda_function" "trigger_retraining" {
  function_name = "${var.project_name}-trigger-retraining"
  role          = aws_iam_role.lambda_trigger.arn
  handler       = "trigger_retraining.handler"
  runtime       = "python3.11"
  timeout       = 60
  memory_size   = 128

  # TODO: Replace with actual deployment package
  filename = "lambda_placeholder.zip"

  environment {
    variables = {
      PIPELINE_NAME = "${var.project_name}-pipeline"
      AWS_REGION    = var.aws_region
    }
  }
}

###############################################################################
# EventBridge Rule - Scheduled Retraining
###############################################################################

resource "aws_cloudwatch_event_rule" "scheduled_retraining" {
  name                = "${var.project_name}-scheduled-retraining"
  description         = "Triggers ML pipeline retraining on a schedule"
  schedule_expression = var.retraining_schedule

  # TODO: Set to ENABLED when ready for production
  state = "DISABLED"
}

resource "aws_cloudwatch_event_target" "retraining_lambda" {
  rule      = aws_cloudwatch_event_rule.scheduled_retraining.name
  target_id = "TriggerRetrainingLambda"
  arn       = aws_lambda_function.trigger_retraining.arn
}

resource "aws_lambda_permission" "allow_eventbridge" {
  statement_id  = "AllowEventBridgeInvoke"
  action        = "lambda:InvokeFunction"
  function_name = aws_lambda_function.trigger_retraining.function_name
  principal     = "events.amazonaws.com"
  source_arn    = aws_cloudwatch_event_rule.scheduled_retraining.arn
}

###############################################################################
# Outputs
###############################################################################

output "s3_bucket_name" {
  description = "S3 bucket for pipeline data and artifacts"
  value       = aws_s3_bucket.pipeline_data.id
}

output "sagemaker_execution_role_arn" {
  description = "SageMaker pipeline execution role ARN"
  value       = aws_iam_role.sagemaker_execution.arn
}

output "model_package_group_name" {
  description = "SageMaker Model Registry group name"
  value       = aws_sagemaker_model_package_group.registry.model_package_group_name
}

output "lambda_function_name" {
  description = "Retraining trigger Lambda function name"
  value       = aws_lambda_function.trigger_retraining.function_name
}
