"""
Model Architecture for Eyelid Classification

This module implements the CNN model architecture for classifying eyelid types
(single-lid vs double-lid) using EfficientNet as the backbone.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models
import pytorch_lightning as pl
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
import torchmetrics
from typing import Dict, Any, Optional, Tuple
import logging

from ..configs.config import ModelConfig, TrainingConfig

logger = logging.getLogger(__name__)


class EyelidClassifier(pl.LightningModule):
    """
    EfficientNet-based classifier for eyelid type classification.
    
    This model uses transfer learning with EfficientNet backbone and includes:
    - Batch normalization and dropout for regularization
    - Class weights for handling imbalanced datasets
    - Comprehensive metrics tracking
    - Flexible optimizer configuration
    """
    
    def __init__(
        self,
        model_config: ModelConfig,
        training_config: TrainingConfig,
        class_weights: Optional[torch.Tensor] = None
    ):
        super().__init__()
        self.save_hyperparameters()
        
        self.model_config = model_config
        self.training_config = training_config
        self.num_classes = model_config.num_classes
        
        # Initialize the backbone model
        self._build_model()
        
        # Loss function with class weights
        if class_weights is not None:
            self.criterion = nn.CrossEntropyLoss(weight=class_weights)
            logger.info(f"Using weighted loss with weights: {class_weights}")
        else:
            self.criterion = nn.CrossEntropyLoss()
            logger.info("Using standard CrossEntropyLoss")
        
        # Metrics
        self._init_metrics()
        
        # Learning rate for logging
        self.learning_rate = training_config.learning_rate
        
    def _build_model(self):
        """Build the EfficientNet-based model architecture."""
        # Load pre-trained EfficientNet
        if self.model_config.backbone == "efficientnet_b0":
            self.backbone = models.efficientnet_b0(weights='IMAGENET1K_V1')
            feature_dim = 1280
        elif self.model_config.backbone == "efficientnet_b1":
            self.backbone = models.efficientnet_b1(weights='IMAGENET1K_V1')
            feature_dim = 1280
        elif self.model_config.backbone == "efficientnet_b2":
            self.backbone = models.efficientnet_b2(weights='IMAGENET1K_V1')
            feature_dim = 1408
        else:
            raise ValueError(f"Unsupported backbone: {self.model_config.backbone}")
        
        # Replace the classifier head
        self.backbone.classifier = nn.Sequential(
            nn.Dropout(p=self.model_config.dropout_rate, inplace=True),
            nn.Linear(feature_dim, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.Dropout(p=self.model_config.dropout_rate),
            nn.Linear(512, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.Dropout(p=self.model_config.dropout_rate),
            nn.Linear(256, self.num_classes)
        )
        
        # Freeze backbone layers if specified
        if self.model_config.freeze_backbone:
            for param in self.backbone.features.parameters():
                param.requires_grad = False
            logger.info("Backbone layers frozen for transfer learning")
        
    def _init_metrics(self):
        """Initialize metrics for tracking performance."""
        # Accuracy
        self.train_acc = torchmetrics.Accuracy(task='multiclass', num_classes=self.num_classes)
        self.val_acc = torchmetrics.Accuracy(task='multiclass', num_classes=self.num_classes)
        self.test_acc = torchmetrics.Accuracy(task='multiclass', num_classes=self.num_classes)
        
        # F1 Score
        self.train_f1 = torchmetrics.F1Score(task='multiclass', num_classes=self.num_classes, average='weighted')
        self.val_f1 = torchmetrics.F1Score(task='multiclass', num_classes=self.num_classes, average='weighted')
        self.test_f1 = torchmetrics.F1Score(task='multiclass', num_classes=self.num_classes, average='weighted')
        
        # Precision and Recall
        self.val_precision = torchmetrics.Precision(task='multiclass', num_classes=self.num_classes, average='weighted')
        self.val_recall = torchmetrics.Recall(task='multiclass', num_classes=self.num_classes, average='weighted')
        
        # Confusion Matrix
        self.val_confmat = torchmetrics.ConfusionMatrix(task='multiclass', num_classes=self.num_classes)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass through the model."""
        return self.backbone(x)
    
    def training_step(self, batch: Tuple[torch.Tensor, torch.Tensor], batch_idx: int) -> torch.Tensor:
        """Training step."""
        images, labels = batch
        logits = self(images)
        loss = self.criterion(logits, labels)
        
        # Calculate metrics
        preds = torch.argmax(logits, dim=1)
        self.train_acc(preds, labels)
        self.train_f1(preds, labels)
        
        # Log metrics
        self.log('train_loss', loss, on_step=True, on_epoch=True, prog_bar=True)
        self.log('train_acc', self.train_acc, on_step=False, on_epoch=True, prog_bar=True)
        self.log('train_f1', self.train_f1, on_step=False, on_epoch=True)
        
        return loss
    
    def validation_step(self, batch: Tuple[torch.Tensor, torch.Tensor], batch_idx: int) -> torch.Tensor:
        """Validation step."""
        images, labels = batch
        logits = self(images)
        loss = self.criterion(logits, labels)
        
        # Calculate metrics
        preds = torch.argmax(logits, dim=1)
        self.val_acc(preds, labels)
        self.val_f1(preds, labels)
        self.val_precision(preds, labels)
        self.val_recall(preds, labels)
        self.val_confmat(preds, labels)
        
        # Log metrics
        self.log('val_loss', loss, on_step=False, on_epoch=True, prog_bar=True)
        self.log('val_acc', self.val_acc, on_step=False, on_epoch=True, prog_bar=True)
        self.log('val_f1', self.val_f1, on_step=False, on_epoch=True)
        self.log('val_precision', self.val_precision, on_step=False, on_epoch=True)
        self.log('val_recall', self.val_recall, on_step=False, on_epoch=True)
        
        return loss
    
    def test_step(self, batch: Tuple[torch.Tensor, torch.Tensor], batch_idx: int) -> torch.Tensor:
        """Test step."""
        images, labels = batch
        logits = self(images)
        loss = self.criterion(logits, labels)
        
        # Calculate metrics
        preds = torch.argmax(logits, dim=1)
        self.test_acc(preds, labels)
        self.test_f1(preds, labels)
        
        # Log metrics
        self.log('test_loss', loss, on_step=False, on_epoch=True)
        self.log('test_acc', self.test_acc, on_step=False, on_epoch=True)
        self.log('test_f1', self.test_f1, on_step=False, on_epoch=True)
        
        return loss
    
    def configure_optimizers(self) -> Dict[str, Any]:
        """Configure optimizers and learning rate schedulers."""
        # Optimizer
        optimizer = AdamW(
            self.parameters(),
            lr=self.training_config.learning_rate,
            weight_decay=self.training_config.weight_decay
        )
        
        # Learning rate scheduler
        scheduler = CosineAnnealingLR(
            optimizer,
            T_max=self.training_config.max_epochs,
            eta_min=self.training_config.learning_rate * 0.01
        )
        
        return {
            'optimizer': optimizer,
            'lr_scheduler': {
                'scheduler': scheduler,
                'monitor': 'val_loss',
                'interval': 'epoch',
                'frequency': 1,
            }
        }
    
    def predict_step(self, batch: torch.Tensor, batch_idx: int) -> torch.Tensor:
        """Prediction step for inference."""
        if isinstance(batch, tuple):
            images = batch[0]
        else:
            images = batch
            
        logits = self(images)
        probabilities = F.softmax(logits, dim=1)
        predictions = torch.argmax(logits, dim=1)
        
        return {
            'predictions': predictions,
            'probabilities': probabilities,
            'logits': logits
        }
    
    def get_model_summary(self) -> str:
        """Get a summary of the model architecture."""
        total_params = sum(p.numel() for p in self.parameters())
        trainable_params = sum(p.numel() for p in self.parameters() if p.requires_grad)
        
        summary = f"""
Model Summary:
- Backbone: {self.model_config.backbone}
- Number of classes: {self.num_classes}
- Total parameters: {total_params:,}
- Trainable parameters: {trainable_params:,}
- Dropout rate: {self.model_config.dropout_rate}
- Frozen backbone: {self.model_config.freeze_backbone}
        """
        return summary.strip()


class ModelFactory:
    """Factory class for creating model instances."""
    
    @staticmethod
    def create_model(
        model_config: ModelConfig,
        training_config: TrainingConfig,
        class_weights: Optional[torch.Tensor] = None
    ) -> EyelidClassifier:
        """Create a model instance with the given configuration."""
        model = EyelidClassifier(
            model_config=model_config,
            training_config=training_config,
            class_weights=class_weights
        )
        
        logger.info("Created EyelidClassifier model")
        logger.info(model.get_model_summary())
        
        return model
    
    @staticmethod
    def load_from_checkpoint(
        checkpoint_path: str,
        model_config: ModelConfig,
        training_config: TrainingConfig,
        class_weights: Optional[torch.Tensor] = None
    ) -> EyelidClassifier:
        """Load a model from a checkpoint."""
        model = EyelidClassifier.load_from_checkpoint(
            checkpoint_path,
            model_config=model_config,
            training_config=training_config,
            class_weights=class_weights
        )
        
        logger.info(f"Loaded model from checkpoint: {checkpoint_path}")
        return model


# Export the main classes
__all__ = ['EyelidClassifier', 'ModelFactory']
