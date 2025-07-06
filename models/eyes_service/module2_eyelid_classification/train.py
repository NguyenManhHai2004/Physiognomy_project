"""
Training Script for Eyelid Classification on Modal

This script handles the complete training pipeline for the eyelid classification model,
including data loading, model training, validation, and model saving.
"""

import argparse
import logging
import os
import sys
from pathlib import Path
from typing import Optional

import torch
import pytorch_lightning as pl
from pytorch_lightning.callbacks import ModelCheckpoint, EarlyStopping, LearningRateMonitor
from pytorch_lightning.loggers import WandbLogger
import wandb

# Add project root to path
sys.path.append(str(Path(__file__).parent))

from models.eyelid_classifier import EyelidClassifier, ModelFactory
from data.datamodule import EyeDataModule
from configs.config import Config, ModelConfig, TrainingConfig, DataConfig

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def setup_environment():
    """Set up the training environment."""
    # Set random seeds for reproducibility
    pl.seed_everything(42, workers=True)
    
    # Set torch settings
    torch.set_float32_matmul_precision('medium')  # For better performance on modern GPUs
    
    logger.info("Environment setup completed")


def train_model(
    data_dir: str,
    output_dir: str = "outputs",
    learning_rate: float = 1e-3,
    batch_size: int = 32,
    max_epochs: int = 100,
    backbone: str = "efficientnet_b1",
    use_class_weights: bool = True,
    wandb_project: str = "eyelid-classification",
    run_name: Optional[str] = None,
    resume_from_checkpoint: Optional[str] = None,
    **kwargs
) -> str:
    """
    Train the eyelid classification model.
    
    Args:
        data_dir: Directory containing train/val/test data
        output_dir: Directory to save outputs
        learning_rate: Learning rate for training
        batch_size: Batch size for training
        max_epochs: Maximum number of epochs
        backbone: Model backbone architecture
        use_class_weights: Whether to use class weights for imbalanced data
        wandb_project: Weights & Biases project name
        run_name: Run name for logging
        resume_from_checkpoint: Path to checkpoint to resume from
        
    Returns:
        str: Path to the best model checkpoint
    """
    
    # Setup environment
    setup_environment()
    
    # Create output directory
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    checkpoints_dir = output_path / "checkpoints"
    checkpoints_dir.mkdir(exist_ok=True)
    
    # Setup configuration
    config = Config()
    config.training.learning_rate = learning_rate
    config.data.batch_size = batch_size
    config.training.max_epochs = max_epochs
    config.model.backbone = backbone
    config.training.wandb_project = wandb_project
    
    logger.info(f"Training configuration:")
    logger.info(f"  Data directory: {data_dir}")
    logger.info(f"  Output directory: {output_dir}")
    logger.info(f"  Learning rate: {learning_rate}")
    logger.info(f"  Batch size: {batch_size}")
    logger.info(f"  Max epochs: {max_epochs}")
    logger.info(f"  Backbone: {backbone}")
    logger.info(f"  Use class weights: {use_class_weights}")
    
    # Initialize WandB logger
    wandb_logger = WandbLogger(
        project=wandb_project,
        name=run_name or f"eyelid-{backbone}-lr{learning_rate}-bs{batch_size}",
        log_model=True,
        save_dir=str(output_path)
    )
    
    # Log configuration to WandB
    wandb_logger.experiment.config.update({
        "learning_rate": learning_rate,
        "batch_size": batch_size,
        "max_epochs": max_epochs,
        "backbone": backbone,
        "use_class_weights": use_class_weights,
        "data_dir": data_dir,
        "image_size": config.data.image_size,
        "dropout_rate": config.model.dropout_rate,
        "weight_decay": config.training.weight_decay,
    })
    
    # Setup data module
    logger.info("Setting up data module...")
    data_module = EyeDataModule(
        data_dir=data_dir,
        config=config.data,
        augmentation_config=config.augmentation,
        use_weighted_sampler=use_class_weights
    )
    data_module.setup()
    
    # Log data statistics
    class_distribution = data_module.get_class_distribution()
    logger.info(f"Data distribution: {class_distribution}")
    wandb_logger.experiment.config.update({"data_distribution": class_distribution})
    
    # Calculate class weights if requested
    class_weights = None
    if use_class_weights:
        class_weights = data_module.get_class_weights()
        logger.info(f"Using class weights: {class_weights}")
        wandb_logger.experiment.config.update({"class_weights": class_weights.tolist()})
    
    # Initialize model
    logger.info("Initializing model...")
    model = ModelFactory.create_model(
        model_config=config.model,
        training_config=config.training,
        class_weights=class_weights
    )
    
    # Log model summary
    logger.info(model.get_model_summary())
    
    # Callbacks
    checkpoint_callback = ModelCheckpoint(
        dirpath=str(checkpoints_dir),
        filename="eyelid_classifier_best",
        monitor="val_f1",
        mode="max",
        save_top_k=1,
        save_last=True,
        verbose=True
    )
    
    early_stopping = EarlyStopping(
        monitor="val_f1",
        mode="max",
        patience=config.training.early_stopping_patience,
        verbose=True,
        check_finite=True
    )
    
    lr_monitor = LearningRateMonitor(
        logging_interval="epoch",
        log_momentum=True
    )
    
    # Trainer
    trainer = pl.Trainer(
        max_epochs=config.training.max_epochs,
        accelerator="gpu" if torch.cuda.is_available() else "cpu",
        devices=1,
        precision="16-mixed" if config.training.mixed_precision else "32-true",
        callbacks=[checkpoint_callback, early_stopping, lr_monitor],
        logger=wandb_logger,
        log_every_n_steps=10,
        val_check_interval=1.0,
        gradient_clip_val=config.training.gradient_clip_val,
        enable_model_summary=True,
        deterministic=True,
        benchmark=False,  # Set to True for consistent input sizes
        enable_progress_bar=True,
        enable_checkpointing=True,
    )
    
    # Train the model
    logger.info("Starting training...")
    trainer.fit(
        model,
        datamodule=data_module,
        ckpt_path=resume_from_checkpoint
    )
    
    # Test the best model
    logger.info("Testing best model...")
    best_model_path = checkpoint_callback.best_model_path
    if best_model_path:
        test_results = trainer.test(
            model,
            datamodule=data_module,
            ckpt_path=best_model_path
        )
        
        # Log test results to WandB
        if test_results:
            wandb_logger.experiment.log({"final_test_results": test_results[0]})
    else:
        logger.warning("No best model checkpoint found")
        best_model_path = checkpoint_callback.last_model_path
    
    # Save final model info
    model_info = {
        "best_model_path": best_model_path,
        "best_val_f1": float(checkpoint_callback.best_model_score),
        "total_epochs": trainer.current_epoch,
        "model_config": config.model.__dict__,
        "training_config": config.training.__dict__,
    }
    
    # Save model info to file
    import json
    with open(output_path / "model_info.json", "w") as f:
        json.dump(model_info, f, indent=2)
    
    logger.info(f"Training completed!")
    logger.info(f"Best model saved at: {best_model_path}")
    logger.info(f"Best validation F1 score: {checkpoint_callback.best_model_score:.4f}")
    
    # Finish WandB run
    wandb.finish()
    
    return best_model_path


def main():
    """Main training function with CLI arguments."""
    parser = argparse.ArgumentParser(description="Train Eyelid Classification Model")
    
    # Data arguments
    parser.add_argument("--data-dir", type=str, required=True,
                       help="Directory containing train/val/test data")
    parser.add_argument("--output-dir", type=str, default="outputs",
                       help="Directory to save outputs")
    
    # Training arguments
    parser.add_argument("--learning-rate", type=float, default=1e-3,
                       help="Learning rate for training")
    parser.add_argument("--batch-size", type=int, default=32,
                       help="Batch size for training")
    parser.add_argument("--max-epochs", type=int, default=100,
                       help="Maximum number of epochs")
    parser.add_argument("--backbone", type=str, default="efficientnet_b1",
                       choices=["efficientnet_b0", "efficientnet_b1", "efficientnet_b2"],
                       help="Model backbone architecture")
    
    # Other arguments
    parser.add_argument("--no-class-weights", action="store_true",
                       help="Disable class weights for imbalanced data")
    parser.add_argument("--wandb-project", type=str, default="eyelid-classification",
                       help="Weights & Biases project name")
    parser.add_argument("--run-name", type=str, default=None,
                       help="Run name for logging")
    parser.add_argument("--resume-from-checkpoint", type=str, default=None,
                       help="Path to checkpoint to resume from")
    
    args = parser.parse_args()
    
    # Train the model
    try:
        best_model_path = train_model(
            data_dir=args.data_dir,
            output_dir=args.output_dir,
            learning_rate=args.learning_rate,
            batch_size=args.batch_size,
            max_epochs=args.max_epochs,
            backbone=args.backbone,
            use_class_weights=not args.no_class_weights,
            wandb_project=args.wandb_project,
            run_name=args.run_name,
            resume_from_checkpoint=args.resume_from_checkpoint
        )
        
        print(f"\n✅ Training completed successfully!")
        print(f"📁 Best model saved at: {best_model_path}")
        
    except Exception as e:
        logger.error(f"Training failed: {e}")
        raise


if __name__ == "__main__":
    main()
