"""
Model Architecture for Eyelid Classification

This module implements the CNN model architecture for classifying eyelid types
(single-lid vs double-lid) using EfficientNet as the backbone.

Features:
- EfficientNet-B1 backbone with pretrained ImageNet weights
- Binary classification with BCEWithLogitsLoss
- Class weighting for imbalanced datasets
- Comprehensive metrics tracking (F1, precision, recall)
- AdamW optimizer with CosineAnnealingLR and warmup
- Industrial-grade training pipeline
- WandB logging integration
- Modal cloud deployment ready
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import timm
import pytorch_lightning as pl
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR
import torchmetrics
from typing import Dict, Any, Optional, Tuple
import logging
import math
import wandb

from configs.config import ModelConfig, TrainingConfig

logger = logging.getLogger(__name__)


class EyelidClassifier(pl.LightningModule):
    """
    EfficientNet-B1 based binary classifier for eyelid type classification.
    
    This model uses transfer learning with EfficientNet-B1 backbone and includes:
    - Binary classification with BCEWithLogitsLoss
    - Class weights for handling imbalanced datasets
    - Comprehensive metrics tracking (F1, precision, recall per class)
    - AdamW optimizer with CosineAnnealingLR and warmup
    - WandB logging integration
    - Industrial-grade training pipeline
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
        
        # Initialize the backbone model
        self._build_model()
        
        # Binary classification loss with class weights
        if class_weights is not None:
            # For binary classification, we need to convert class weights
            pos_weight = class_weights[1] / class_weights[0] if len(class_weights) == 2 else None
            self.criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
            logger.info(f"Using weighted BCEWithLogitsLoss with pos_weight: {pos_weight}")
        else:
            self.criterion = nn.BCEWithLogitsLoss()
            logger.info("Using standard BCEWithLogitsLoss")
        
        # Metrics for binary classification
        self._init_metrics()
        
        # Learning rate for logging
        self.learning_rate = training_config.learning_rate
        
    def _build_model(self):
        """Build the EfficientNet-B1 based model architecture using timm."""
        # Load pre-trained EfficientNet from timm
        if self.model_config.backbone == "efficientnet_b0":
            model_name = "efficientnet_b0"
            feature_dim = 1280
        elif self.model_config.backbone == "efficientnet_b1":
            model_name = "efficientnet_b1"
            feature_dim = 1280
        elif self.model_config.backbone == "efficientnet_b2":
            model_name = "efficientnet_b2" 
            feature_dim = 1408
        else:
            # Default to EfficientNet-B1 for best performance
            model_name = "efficientnet_b1"
            feature_dim = 1280
            logger.warning(f"Unsupported backbone {self.model_config.backbone}, using efficientnet_b1")
        
        # Create model with pretrained weights
        self.backbone = timm.create_model(
            model_name,
            pretrained=self.model_config.pretrained,
            num_classes=0,  # Remove classifier head
            global_pool='avg'
        )
        
        # Create custom classifier for binary classification with sigmoid activation
        self.classifier = nn.Sequential(
            nn.Dropout(p=self.model_config.dropout_rate),
            nn.Linear(feature_dim, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.Dropout(p=self.model_config.dropout_rate),
            nn.Linear(512, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.Dropout(p=self.model_config.dropout_rate),
            nn.Linear(256, 1)  # Single output for binary classification
        )
        
        # Freeze backbone layers if specified
        if self.model_config.freeze_backbone:
            for param in self.backbone.parameters():
                param.requires_grad = False
            logger.info("Backbone layers frozen for transfer learning")
        
        logger.info(f"Created {model_name} model with {feature_dim} features")
        
    def _init_metrics(self):
        """Initialize metrics for binary classification tracking."""
        # Binary accuracy
        self.train_acc = torchmetrics.Accuracy(task='binary')
        self.val_acc = torchmetrics.Accuracy(task='binary')
        self.test_acc = torchmetrics.Accuracy(task='binary')
        
        # Binary F1 Score
        self.train_f1 = torchmetrics.F1Score(task='binary')
        self.val_f1 = torchmetrics.F1Score(task='binary')
        self.test_f1 = torchmetrics.F1Score(task='binary')
        
        # Per-class metrics for detailed analysis
        self.val_precision = torchmetrics.Precision(task='binary')
        self.val_recall = torchmetrics.Recall(task='binary')
        self.val_specificity = torchmetrics.Specificity(task='binary')
        
        # Additional metrics for comprehensive evaluation
        self.val_auroc = torchmetrics.AUROC(task='binary')
        self.val_auprc = torchmetrics.AveragePrecision(task='binary')
        
        # Confusion Matrix for binary classification
        self.val_confmat = torchmetrics.ConfusionMatrix(task='binary')
        
        logger.info("Initialized binary classification metrics")
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass through the model."""
        features = self.backbone(x)
        logits = self.classifier(features)
        return logits.squeeze(-1)  # Remove last dimension for binary classification
    
    def training_step(self, batch: Tuple[torch.Tensor, torch.Tensor], batch_idx: int) -> torch.Tensor:
        """Training step for binary classification."""
        images, labels = batch
        logits = self(images)
        
        # Convert labels to float for BCEWithLogitsLoss
        labels = labels.float()
        loss = self.criterion(logits, labels)
        
        # Calculate metrics
        preds = torch.sigmoid(logits) > 0.5  # Binary predictions
        self.train_acc(preds, labels.bool())
        self.train_f1(preds, labels.bool())
        
        # Log metrics
        self.log('train_loss', loss, on_step=True, on_epoch=True, prog_bar=True)
        self.log('train_acc', self.train_acc, on_step=False, on_epoch=True, prog_bar=True)
        self.log('train_f1', self.train_f1, on_step=False, on_epoch=True)
        self.log('lr', self.optimizers().param_groups[0]['lr'], on_step=True, on_epoch=False)
        
        # Log to WandB if available
        if isinstance(self.logger, pl.loggers.WandbLogger):
            self.logger.experiment.log({
                'train_loss_step': loss,
                'learning_rate': self.optimizers().param_groups[0]['lr'],
                'epoch': self.current_epoch,
                'global_step': self.global_step
            })
        
        return loss
    
    def validation_step(self, batch: Tuple[torch.Tensor, torch.Tensor], batch_idx: int) -> torch.Tensor:
        """Validation step for binary classification."""
        images, labels = batch
        logits = self(images)
        
        # Convert labels to float for BCEWithLogitsLoss
        labels = labels.float()
        loss = self.criterion(logits, labels)
        
        # Calculate probabilities and predictions
        probabilities = torch.sigmoid(logits)
        preds = probabilities > 0.5
        
        # Update metrics
        self.val_acc(preds, labels.bool())
        self.val_f1(preds, labels.bool())
        self.val_precision(preds, labels.bool())
        self.val_recall(preds, labels.bool())
        self.val_specificity(preds, labels.bool())
        self.val_auroc(probabilities, labels.bool())
        self.val_auprc(probabilities, labels.bool())
        self.val_confmat(preds, labels.bool())
        
        # Log metrics
        self.log('val_loss', loss, on_step=False, on_epoch=True, prog_bar=True)
        self.log('val_acc', self.val_acc, on_step=False, on_epoch=True, prog_bar=True)
        self.log('val_f1', self.val_f1, on_step=False, on_epoch=True, prog_bar=True)
        self.log('val_precision', self.val_precision, on_step=False, on_epoch=True)
        self.log('val_recall', self.val_recall, on_step=False, on_epoch=True)
        self.log('val_specificity', self.val_specificity, on_step=False, on_epoch=True)
        self.log('val_auroc', self.val_auroc, on_step=False, on_epoch=True)
        self.log('val_auprc', self.val_auprc, on_step=False, on_epoch=True)
        
        return loss
    
    def on_validation_epoch_end(self):
        """Log confusion matrix at the end of validation epoch."""
        if isinstance(self.logger, pl.loggers.WandbLogger):
            # Get confusion matrix
            confmat = self.val_confmat.compute()
            
            # Create WandB confusion matrix
            class_names = ["single", "double"]
            wandb_confmat = wandb.plot.confusion_matrix(
                probs=None,
                y_true=confmat.flatten(),
                preds=confmat.flatten(),
                class_names=class_names
            )
            
            self.logger.experiment.log({
                "confusion_matrix": wandb_confmat,
                "epoch": self.current_epoch
            })
    
    def test_step(self, batch: Tuple[torch.Tensor, torch.Tensor], batch_idx: int) -> torch.Tensor:
        """Test step for binary classification."""
        images, labels = batch
        logits = self(images)
        
        # Convert labels to float for BCEWithLogitsLoss
        labels = labels.float()
        loss = self.criterion(logits, labels)
        
        # Calculate metrics
        preds = torch.sigmoid(logits) > 0.5
        self.test_acc(preds, labels.bool())
        self.test_f1(preds, labels.bool())
        
        # Log metrics
        self.log('test_loss', loss, on_step=False, on_epoch=True)
        self.log('test_acc', self.test_acc, on_step=False, on_epoch=True)
        self.log('test_f1', self.test_f1, on_step=False, on_epoch=True)
        
        return loss
    
    def configure_optimizers(self) -> Dict[str, Any]:
        """Configure optimizers and learning rate schedulers with warmup."""
        # Optimizer
        optimizer = AdamW(
            self.parameters(),
            lr=self.training_config.learning_rate,
            weight_decay=self.training_config.weight_decay,
            betas=(0.9, 0.999),
            eps=1e-8
        )
        
        # Calculate warmup steps (10% of total training steps)
        warmup_epochs = max(1, self.training_config.max_epochs // 10)
        
        # Warmup scheduler
        warmup_scheduler = LinearLR(
            optimizer,
            start_factor=0.1,
            end_factor=1.0,
            total_iters=warmup_epochs
        )
        
        # Cosine annealing scheduler
        cosine_scheduler = CosineAnnealingLR(
            optimizer,
            T_max=self.training_config.max_epochs - warmup_epochs,
            eta_min=self.training_config.learning_rate * 0.01
        )
        
        # Sequential scheduler: warmup -> cosine annealing
        scheduler = SequentialLR(
            optimizer,
            schedulers=[warmup_scheduler, cosine_scheduler],
            milestones=[warmup_epochs]
        )
        
        return {
            'optimizer': optimizer,
            'lr_scheduler': {
                'scheduler': scheduler,
                'monitor': 'val_f1',
                'mode': 'max',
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
        probabilities = torch.sigmoid(logits)
        predictions = probabilities > 0.5
        
        return {
            'predictions': predictions,
            'probabilities': probabilities,
            'logits': logits,
            'confidence': torch.max(torch.stack([probabilities, 1 - probabilities], dim=1), dim=1)[0]
        }
    
    def get_model_summary(self) -> str:
        """Get a summary of the model architecture."""
        total_params = sum(p.numel() for p in self.parameters())
        trainable_params = sum(p.numel() for p in self.parameters() if p.requires_grad)
        
        summary = f"""
Model Summary:
- Architecture: Binary EyelidClassifier
- Backbone: {self.model_config.backbone}
- Task: Binary classification (single vs double eyelid)
- Input size: 224x224x3
- Total parameters: {total_params:,}
- Trainable parameters: {trainable_params:,}
- Dropout rate: {self.model_config.dropout_rate}
- Frozen backbone: {self.model_config.freeze_backbone}
- Loss function: BCEWithLogitsLoss
- Optimizer: AdamW with CosineAnnealingLR + Warmup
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
