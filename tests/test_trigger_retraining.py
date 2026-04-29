"""Tests for src/trigger_retraining.py"""
import json
import os
import sys
from unittest.mock import MagicMock, patch

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))


class TestBuildParameters:
    def test_empty_event_returns_empty_list(self):
        from src.trigger_retraining import _build_parameters
        result = _build_parameters({})
        assert result == []

    def test_input_data_uri_extracted(self):
        from src.trigger_retraining import _build_parameters
        event = {"pipeline_parameters": {"input_data_uri": "s3://bucket/data/"}}
        result = _build_parameters(event)
        assert any(p["Name"] == "InputDataUri" for p in result)
        assert result[0]["Value"] == "s3://bucket/data/"

    def test_accuracy_threshold_extracted(self):
        from src.trigger_retraining import _build_parameters
        event = {"pipeline_parameters": {"accuracy_threshold": 0.85}}
        result = _build_parameters(event)
        assert any(p["Name"] == "AccuracyThreshold" for p in result)

    def test_multiple_overrides(self):
        from src.trigger_retraining import _build_parameters
        event = {"pipeline_parameters": {
            "input_data_uri": "s3://bucket/data/",
            "training_instance_type": "ml.m5.xlarge",
            "accuracy_threshold": 0.82,
        }}
        result = _build_parameters(event)
        assert len(result) == 3


class TestHandler:
    @patch("src.trigger_retraining.sagemaker_client")
    def test_success_response(self, mock_client):
        mock_client.start_pipeline_execution.return_value = {
            "PipelineExecutionArn": "arn:aws:sagemaker:eu-west-1:123456789:pipeline/test/execution/abc"
        }
        from src.trigger_retraining import handler
        response = handler({}, MagicMock())
        assert response["statusCode"] == 200
        body = json.loads(response["body"])
        assert "execution_arn" in body

    @patch("src.trigger_retraining.sagemaker_client")
    def test_pipeline_not_found(self, mock_client):
        mock_client.start_pipeline_execution.side_effect = (
            mock_client.exceptions.ResourceNotFound()
        )
        mock_client.exceptions.ResourceNotFound = Exception
        from src.trigger_retraining import handler
        response = handler({}, MagicMock())
        # Should handle gracefully
        assert response["statusCode"] in (404, 500)
