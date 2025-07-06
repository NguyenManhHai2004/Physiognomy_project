"""
Eyelid Classification Module

A complete pipeline for binary eyelid classification (single-lid vs double-lid)
using EfficientNet backbone and PyTorch Lightning.
"""

__version__ = "1.0.0"

from .models.eyelid_classifier import EyelidClassifier, ModelFactory
from .data.datamodule import EyeDataModule, EyeCropDataset
from .utils.eye_cropper import EyeCropper
from .utils.metrics import MetricsCalculator, TrainingMetricsTracker

__all__ = [
    "EyelidClassifier",
    "ModelFactory", 
    "EyeDataModule",
    "EyeCropDataset",
    "EyeCropper",
    "MetricsCalculator",
    "TrainingMetricsTracker"
]
