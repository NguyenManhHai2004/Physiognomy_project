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
    backbone: str = "efficientnet_b1"  # Use EfficientNet-B1 for optimal performance
    num_classes: int = 2  # Keep for compatibility, but using binary classification
    pretrained: bool = True
    dropout_rate: float = 0.3
    freeze_backbone: bool = False

@dataclass
class TrainingConfig:
    """Training-related configuration"""
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    max_epochs: int = 100
    early_stopping_patience: int = 15
    min_lr: float = 1e-6
    warmup_epochs: int = 5
    mixed_precision: bool = True
    gradient_clip_val: float = 1.0
    seed: int = 42
    use_wandb: bool = True
    wandb_project: str = "eyelid-classification"
    compile_model: bool = True  # PyTorch 2.0 model compilation
    scheduler_type: str = "cosine"  # cosine, linear, or step

@dataclass
class ModalConfig:
    """Modal deployment configuration"""
    gpu_type: str = "A100"  # A100 for training, T4 for inference
    inference_gpu: str = "T4"
    timeout_minutes: int = 120  # 2 hours for complete training
    volume_size_gb: int = 50
    python_version: str = "3.10"
    app_name: str = "eyelid-classifier"

@dataclass
class EvaluationConfig:
    """Evaluation-related configuration"""
    threshold: float = 0.5
    save_predictions: bool = True
    save_confusion_matrix: bool = True
    save_gradcam: bool = True
    gradcam_target_layer: str = "backbone.conv_head"  # For EfficientNet
    num_gradcam_samples: int = 20


@dataclass
class AugmentationConfig:
    """Data augmentation configuration"""
    horizontal_flip_prob: float = 0.5
    brightness_contrast_prob: float = 0.3
    brightness_limit: float = 0.2
    contrast_limit: float = 0.2
    blur_prob: float = 0.2
    blur_limit: int = 3
    rotation_prob: float = 0.3
    rotation_limit: int = 10
    noise_prob: float = 0.1
    normalize_mean: List[float] = field(default_factory=lambda: [0.485, 0.456, 0.406])
    normalize_std: List[float] = field(default_factory=lambda: [0.229, 0.224, 0.225])


@dataclass
class Config:
    """Main configuration class"""
    # Use default_factory to avoid mutable default issues
    data: DataConfig = field(default_factory=lambda: DataConfig())
    model: ModelConfig = field(default_factory=lambda: ModelConfig())
    training: TrainingConfig = field(default_factory=lambda: TrainingConfig())
    modal: ModalConfig = field(default_factory=lambda: ModalConfig())
    evaluation: EvaluationConfig = field(default_factory=lambda: EvaluationConfig())
    augmentation: AugmentationConfig = field(default_factory=lambda: AugmentationConfig())
    
    # Project structure
    project_root: str = field(default_factory=lambda: str(Path(__file__).parent.parent))
    models_dir: str = field(default_factory=lambda: str(Path(__file__).parent.parent / "checkpoints"))
    logs_dir: str = field(default_factory=lambda: str(Path(__file__).parent.parent / "logs"))
    
    def __post_init__(self):
        """Ensure directories exist"""
        os.makedirs(self.models_dir, exist_ok=True)
        os.makedirs(self.logs_dir, exist_ok=True)
