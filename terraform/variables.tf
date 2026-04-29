###############################################################################
# Terraform Variables
###############################################################################

variable "aws_region" {
  description = "AWS region for all resources"
  type        = string
  default     = "us-east-1"
}

variable "project_name" {
  description = "Project name used as a prefix for all resources"
  type        = string
  default     = "mlops-sagemaker-pipeline"
}

variable "environment" {
  description = "Deployment environment (dev, staging, prod)"
  type        = string
  default     = "dev"

  validation {
    condition     = contains(["dev", "staging", "prod"], var.environment)
    error_message = "Environment must be one of: dev, staging, prod."
  }
}

variable "retraining_schedule" {
  description = "EventBridge cron expression for scheduled retraining"
  type        = string
  default     = "rate(7 days)"
  # TODO: Adjust schedule based on data freshness requirements
  # Examples:
  #   "rate(1 day)"        - daily
  #   "rate(7 days)"       - weekly
  #   "cron(0 2 ? * MON *)" - every Monday at 2 AM UTC
}
