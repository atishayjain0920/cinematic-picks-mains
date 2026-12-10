"""Experiment tracking abstraction for MLflow and Weights & Biases."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from utils.logger import LOGGER


class BaseExperimentTracker(ABC):
    """Abstract base interface for MLOps experiment trackers."""

    @abstractmethod
    def log_params(self, params: dict[str, Any]) -> None:
        """Log hyperparameter dictionary."""
        pass

    @abstractmethod
    def log_metrics(self, metrics: dict[str, float]) -> None:
        """Log evaluation metric dictionary."""
        pass

    @abstractmethod
    def log_artifact(self, file_path: str) -> None:
        """Log output artifact file."""
        pass


class NullTracker(BaseExperimentTracker):
    """Default no-op tracker when external tracking tools are disabled."""

    def log_params(self, params: dict[str, Any]) -> None:
        LOGGER.info(f"[NullTracker] Params: {params}")

    def log_metrics(self, metrics: dict[str, float]) -> None:
        LOGGER.info(f"[NullTracker] Metrics: {metrics}")

    def log_artifact(self, file_path: str) -> None:
        LOGGER.info(f"[NullTracker] Artifact: {file_path}")


class MLflowTrackerAdapter(BaseExperimentTracker):
    """Adapter for MLflow experiment tracking."""

    def __init__(self, experiment_name: str = "movieflix-ml") -> None:
        self.experiment_name = experiment_name

    def log_params(self, params: dict[str, Any]) -> None:
        try:
            import mlflow
            mlflow.set_experiment(self.experiment_name)
            mlflow.log_params(params)
        except ImportError:
            LOGGER.warning("mlflow package not installed; falling back to logging.")

    def log_metrics(self, metrics: dict[str, float]) -> None:
        try:
            import mlflow
            mlflow.log_metrics(metrics)
        except ImportError:
            LOGGER.warning("mlflow package not installed.")

    def log_artifact(self, file_path: str) -> None:
        try:
            import mlflow
            mlflow.log_artifact(file_path)
        except ImportError:
            LOGGER.warning("mlflow package not installed.")


class WandbTrackerAdapter(BaseExperimentTracker):
    """Adapter for Weights & Biases experiment tracking."""

    def __init__(self, project_name: str = "movieflix-ml") -> None:
        self.project_name = project_name

    def log_params(self, params: dict[str, Any]) -> None:
        try:
            import wandb
            if wandb.run is not None:
                wandb.config.update(params)
        except ImportError:
            LOGGER.warning("wandb package not installed.")

    def log_metrics(self, metrics: dict[str, float]) -> None:
        try:
            import wandb
            if wandb.run is not None:
                wandb.log(metrics)
        except ImportError:
            LOGGER.warning("wandb package not installed.")

    def log_artifact(self, file_path: str) -> None:
        try:
            import wandb
            if wandb.run is not None:
                artifact = wandb.Artifact(name="model-artifact", type="model")
                artifact.add_file(file_path)
                wandb.log_artifact(artifact)
        except ImportError:
            LOGGER.warning("wandb package not installed.")
