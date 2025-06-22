"""
Configuration classes for the eyelid classification pipeline
"""

from dataclasses import dataclass, field
from typing import Optional, List
import os
from pathlib import Path

@dataclass
class DataConfig:
    """Data-related configuration"""
    dataset_name: str = "eyelid_dataset"
    data_dir: str = "data"
    raw_data_path: str = "data/raw"
    processed_data_path: str = "data/processed"
    train_split: float = 0.8
    val_split: float = 0.15
    test_split: float = 0.05
    image_size: int = 224
    batch_size: int = 32
    num_workers: int = 4

@dataclass
class ModelConfig:
    """Model-related configuration"""
    backbone: str = "efficientnet_b0"
    num_classes: int = 2
    pretrained: bool = True
    dropout_rate: float = 0.3
    freeze_backbone: bool = False

@dataclass
class TrainingConfig:
    """Training-related configuration"""
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    max_epochs: int = 50
    early_stopping_patience: int = 10
    min_lr: float = 1e-6
    mixed_precision: bool = True
    seed: int = 42
    use_wandb: bool = True

@dataclass
class ModalConfig:
    """Modal deployment configuration"""
    gpu_type: str = "A10G"
    inference_gpu: str = "T4"
    timeout_minutes: int = 60
    app_name: str = "eyelid-classifier"

@dataclass
class Config:
    """Main configuration class"""
    # Use default_factory to avoid mutable default issues
    data: DataConfig = field(default_factory=lambda: DataConfig())
    model: ModelConfig = field(default_factory=lambda: ModelConfig())
    training: TrainingConfig = field(default_factory=lambda: TrainingConfig())
    modal: ModalConfig = field(default_factory=lambda: ModalConfig())
    
    # Project structure
    project_root: str = field(default_factory=lambda: str(Path(__file__).parent.parent))
    models_dir: str = field(default_factory=lambda: str(Path(__file__).parent.parent / "checkpoints"))
    logs_dir: str = field(default_factory=lambda: str(Path(__file__).parent.parent / "logs"))
    
    def __post_init__(self):
        """Ensure directories exist"""
        os.makedirs(self.models_dir, exist_ok=True)
        os.makedirs(self.logs_dir, exist_ok=True)
