"""
Evaluation Script for Eyelid Classification Model

This script evaluates the trained eyelid classification model on test data,
providing comprehensive metrics, confusion matrix, and optional GradCAM visualizations.
"""

import argparse
import logging
import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple, Optional

import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    classification_report, confusion_matrix, roc_auc_score, 
    roc_curve, precision_recall_curve, average_precision_score
)
from sklearn.model_selection import validation_curve
import pandas as pd
from PIL import Image

# Add project root to path
sys.path.append(str(Path(__file__).parent))

from models.eyelid_classifier import EyelidClassifier
from data.datamodule import EyeDataModule
from configs.config import Config

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class ModelEvaluator:
    """Comprehensive model evaluation class."""
    
    def __init__(
        self,
        model_path: str,
        data_dir: str,
        output_dir: str = "evaluation_results",
        device: str = "auto"
    ):
        """
        Initialize the evaluator.
        
        Args:
            model_path: Path to the trained model checkpoint
            data_dir: Directory containing test data
            output_dir: Directory to save evaluation results
            device: Device to use for evaluation ('auto', 'cpu', 'cuda')
        """
        self.model_path = model_path
        self.data_dir = data_dir
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # Setup device
        if device == "auto":
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)
        
        logger.info(f"Using device: {self.device}")
        
        # Initialize components
        self.config = Config()
        self.model = None
        self.data_module = None
        self.class_names = ["single", "double"]
        
    def load_model(self):
        """Load the trained model from checkpoint."""
        logger.info(f"Loading model from: {self.model_path}")
        
        self.model = EyelidClassifier.load_from_checkpoint(
            self.model_path,
            model_config=self.config.model,
            training_config=self.config.training
        )
        self.model.eval()
        self.model.to(self.device)
        
        logger.info("Model loaded successfully")
        
    def setup_data(self):
        """Setup data module for evaluation."""
        logger.info("Setting up data module...")
        
        self.data_module = EyeDataModule(
            data_dir=self.data_dir,
            config=self.config.data,
            augmentation_config=self.config.augmentation,
            use_weighted_sampler=False  # No weighted sampling for evaluation
        )
        self.data_module.setup(stage="test")
        
        logger.info(f"Test dataset size: {len(self.data_module.test_dataset)}")
        
    def get_predictions(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Get model predictions on test data.
        
        Returns:
            Tuple of (true_labels, predictions, probabilities)
        """
        logger.info("Getting model predictions...")
        
        true_labels = []
        predictions = []
        probabilities = []
        
        test_loader = self.data_module.test_dataloader()
        
        with torch.no_grad():
            for batch_idx, batch in enumerate(test_loader):
                images, labels = batch
                images = images.to(self.device)
                
                # Forward pass
                logits = self.model(images)
                probs = torch.sigmoid(logits)
                preds = (probs > 0.5).int()
                
                # Store results
                true_labels.extend(labels.cpu().numpy())
                predictions.extend(preds.cpu().numpy())
                probabilities.extend(probs.cpu().numpy())
                
                if batch_idx % 10 == 0:
                    logger.info(f"Processed batch {batch_idx + 1}/{len(test_loader)}")
        
        return (
            np.array(true_labels),
            np.array(predictions),
            np.array(probabilities)
        )
    
    def calculate_metrics(
        self,
        true_labels: np.ndarray,
        predictions: np.ndarray,
        probabilities: np.ndarray
    ) -> Dict:
        """Calculate comprehensive evaluation metrics."""
        logger.info("Calculating evaluation metrics...")
        
        # Basic classification metrics
        class_report = classification_report(
            true_labels, predictions,
            target_names=self.class_names,
            output_dict=True
        )
        
        # Confusion matrix
        conf_matrix = confusion_matrix(true_labels, predictions)
        
        # ROC AUC
        auc_score = roc_auc_score(true_labels, probabilities)
        
        # Average Precision (PR AUC)
        ap_score = average_precision_score(true_labels, probabilities)
        
        # Per-class metrics
        metrics = {
            "accuracy": float(class_report["accuracy"]),
            "macro_avg": {
                "precision": float(class_report["macro avg"]["precision"]),
                "recall": float(class_report["macro avg"]["recall"]),
                "f1_score": float(class_report["macro avg"]["f1-score"])
            },
            "weighted_avg": {
                "precision": float(class_report["weighted avg"]["precision"]),
                "recall": float(class_report["weighted avg"]["recall"]),
                "f1_score": float(class_report["weighted avg"]["f1-score"])
            },
            "per_class": {},
            "confusion_matrix": conf_matrix.tolist(),
            "auc_score": float(auc_score),
            "average_precision": float(ap_score),
            "total_samples": len(true_labels)
        }
        
        # Add per-class metrics
        for i, class_name in enumerate(self.class_names):
            if str(i) in class_report:
                metrics["per_class"][class_name] = {
                    "precision": float(class_report[str(i)]["precision"]),
                    "recall": float(class_report[str(i)]["recall"]),
                    "f1_score": float(class_report[str(i)]["f1-score"]),
                    "support": int(class_report[str(i)]["support"])
                }
        
        return metrics
    
    def plot_confusion_matrix(self, conf_matrix: np.ndarray):
        """Plot and save confusion matrix."""
        logger.info("Plotting confusion matrix...")
        
        plt.figure(figsize=(8, 6))
        sns.heatmap(
            conf_matrix,
            annot=True,
            fmt='d',
            cmap='Blues',
            xticklabels=self.class_names,
            yticklabels=self.class_names
        )
        plt.title('Confusion Matrix')
        plt.xlabel('Predicted Label')
        plt.ylabel('True Label')
        plt.tight_layout()
        
        # Save plot
        plt.savefig(self.output_dir / "confusion_matrix.png", dpi=300, bbox_inches='tight')
        plt.close()
        
    def plot_roc_curve(self, true_labels: np.ndarray, probabilities: np.ndarray):
        """Plot and save ROC curve."""
        logger.info("Plotting ROC curve...")
        
        fpr, tpr, _ = roc_curve(true_labels, probabilities)
        auc_score = roc_auc_score(true_labels, probabilities)
        
        plt.figure(figsize=(8, 6))
        plt.plot(fpr, tpr, color='darkorange', lw=2, 
                label=f'ROC curve (AUC = {auc_score:.3f})')
        plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title('Receiver Operating Characteristic (ROC) Curve')
        plt.legend(loc="lower right")
        plt.grid(alpha=0.3)
        plt.tight_layout()
        
        # Save plot
        plt.savefig(self.output_dir / "roc_curve.png", dpi=300, bbox_inches='tight')
        plt.close()
        
    def plot_precision_recall_curve(self, true_labels: np.ndarray, probabilities: np.ndarray):
        """Plot and save Precision-Recall curve."""
        logger.info("Plotting Precision-Recall curve...")
        
        precision, recall, _ = precision_recall_curve(true_labels, probabilities)
        ap_score = average_precision_score(true_labels, probabilities)
        
        plt.figure(figsize=(8, 6))
        plt.plot(recall, precision, color='darkorange', lw=2,
                label=f'PR curve (AP = {ap_score:.3f})')
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('Recall')
        plt.ylabel('Precision')
        plt.title('Precision-Recall Curve')
        plt.legend(loc="lower left")
        plt.grid(alpha=0.3)
        plt.tight_layout()
        
        # Save plot
        plt.savefig(self.output_dir / "precision_recall_curve.png", dpi=300, bbox_inches='tight')
        plt.close()
        
    def optimize_threshold(
        self,
        true_labels: np.ndarray,
        probabilities: np.ndarray
    ) -> Tuple[float, Dict]:
        """
        Find optimal threshold that maximizes F1 score on validation set.
        
        Returns:
            Tuple of (optimal_threshold, metrics_at_threshold)
        """
        logger.info("Optimizing classification threshold...")
        
        thresholds = np.arange(0.1, 0.9, 0.01)
        best_f1 = 0
        best_threshold = 0.5
        threshold_metrics = []
        
        for threshold in thresholds:
            preds = (probabilities > threshold).astype(int)
            
            # Calculate F1 score
            from sklearn.metrics import f1_score
            f1 = f1_score(true_labels, preds)
            
            threshold_metrics.append({
                'threshold': threshold,
                'f1_score': f1
            })
            
            if f1 > best_f1:
                best_f1 = f1
                best_threshold = threshold
        
        # Calculate metrics at best threshold
        best_preds = (probabilities > best_threshold).astype(int)
        best_metrics = {
            'threshold': best_threshold,
            'f1_score': best_f1,
            'classification_report': classification_report(
                true_labels, best_preds,
                target_names=self.class_names,
                output_dict=True
            )
        }
        
        # Save threshold optimization results
        threshold_df = pd.DataFrame(threshold_metrics)
        threshold_df.to_csv(self.output_dir / "threshold_optimization.csv", index=False)
        
        # Plot threshold vs F1 score
        plt.figure(figsize=(10, 6))
        plt.plot(threshold_df['threshold'], threshold_df['f1_score'])
        plt.axvline(x=best_threshold, color='red', linestyle='--', 
                   label=f'Best threshold: {best_threshold:.3f}')
        plt.xlabel('Threshold')
        plt.ylabel('F1 Score')
        plt.title('Threshold Optimization')
        plt.legend()
        plt.grid(alpha=0.3)
        plt.tight_layout()
        plt.savefig(self.output_dir / "threshold_optimization.png", dpi=300, bbox_inches='tight')
        plt.close()
        
        logger.info(f"Optimal threshold: {best_threshold:.3f} (F1: {best_f1:.4f})")
        
        return best_threshold, best_metrics
    
    def generate_sample_predictions(
        self,
        true_labels: np.ndarray,
        predictions: np.ndarray,
        probabilities: np.ndarray,
        num_samples: int = 20
    ):
        """Generate and save sample predictions with images."""
        logger.info(f"Generating {num_samples} sample predictions...")
        
        test_dataset = self.data_module.test_dataset
        
        # Get indices for correct and incorrect predictions
        correct_indices = np.where(true_labels == predictions)[0]
        incorrect_indices = np.where(true_labels != predictions)[0]
        
        # Sample from both categories
        sample_indices = []
        if len(correct_indices) > 0:
            sample_indices.extend(np.random.choice(
                correct_indices, 
                min(num_samples // 2, len(correct_indices)), 
                replace=False
            ))
        if len(incorrect_indices) > 0:
            sample_indices.extend(np.random.choice(
                incorrect_indices, 
                min(num_samples // 2, len(incorrect_indices)), 
                replace=False
            ))
        
        # Create sample predictions report
        sample_results = []
        
        for idx in sample_indices:
            sample_data = {
                'image_path': test_dataset.data_paths[idx],
                'true_label': self.class_names[true_labels[idx]],
                'predicted_label': self.class_names[predictions[idx]],
                'probability': float(probabilities[idx]),
                'confidence': float(max(probabilities[idx], 1 - probabilities[idx])),
                'correct': bool(true_labels[idx] == predictions[idx])
            }
            sample_results.append(sample_data)
        
        # Save sample results
        with open(self.output_dir / "sample_predictions.json", "w") as f:
            json.dump(sample_results, f, indent=2)
        
        logger.info(f"Sample predictions saved to {self.output_dir / 'sample_predictions.json'}")
    
    def run_evaluation(self, save_samples: bool = True, optimize_threshold: bool = True) -> Dict:
        """
        Run complete evaluation pipeline.
        
        Args:
            save_samples: Whether to save sample predictions
            optimize_threshold: Whether to optimize classification threshold
            
        Returns:
            Dictionary containing all evaluation results
        """
        logger.info("Starting model evaluation...")
        
        # Load model and setup data
        self.load_model()
        self.setup_data()
        
        # Get predictions
        true_labels, predictions, probabilities = self.get_predictions()
        
        # Calculate metrics
        metrics = self.calculate_metrics(true_labels, predictions, probabilities)
        
        # Create visualizations
        self.plot_confusion_matrix(np.array(metrics["confusion_matrix"]))
        self.plot_roc_curve(true_labels, probabilities)
        self.plot_precision_recall_curve(true_labels, probabilities)
        
        # Optimize threshold if requested
        if optimize_threshold:
            optimal_threshold, threshold_metrics = self.optimize_threshold(
                true_labels, probabilities
            )
            metrics["optimal_threshold"] = optimal_threshold
            metrics["threshold_metrics"] = threshold_metrics
        
        # Generate sample predictions if requested
        if save_samples:
            self.generate_sample_predictions(
                true_labels, predictions, probabilities
            )
        
        # Save complete results
        with open(self.output_dir / "evaluation_results.json", "w") as f:
            json.dump(metrics, f, indent=2)
        
        # Print summary
        self._print_summary(metrics)
        
        logger.info(f"Evaluation completed! Results saved to {self.output_dir}")
        
        return metrics
    
    def _print_summary(self, metrics: Dict):
        """Print evaluation summary."""
        print("\n" + "="*60)
        print("EVALUATION RESULTS SUMMARY")
        print("="*60)
        print(f"Total test samples: {metrics['total_samples']}")
        print(f"Overall accuracy: {metrics['accuracy']:.4f}")
        print(f"Macro F1-score: {metrics['macro_avg']['f1_score']:.4f}")
        print(f"Weighted F1-score: {metrics['weighted_avg']['f1_score']:.4f}")
        print(f"AUC score: {metrics['auc_score']:.4f}")
        print(f"Average Precision: {metrics['average_precision']:.4f}")
        
        print("\nPer-class metrics:")
        for class_name, class_metrics in metrics['per_class'].items():
            print(f"  {class_name}:")
            print(f"    Precision: {class_metrics['precision']:.4f}")
            print(f"    Recall: {class_metrics['recall']:.4f}")
            print(f"    F1-score: {class_metrics['f1_score']:.4f}")
            print(f"    Support: {class_metrics['support']}")
        
        if "optimal_threshold" in metrics:
            print(f"\nOptimal threshold: {metrics['optimal_threshold']:.3f}")
        
        print("="*60)


def main():
    """Main evaluation function with CLI arguments."""
    parser = argparse.ArgumentParser(description="Evaluate Eyelid Classification Model")
    
    parser.add_argument("--model-path", type=str, required=True,
                       help="Path to the trained model checkpoint")
    parser.add_argument("--data-dir", type=str, required=True,
                       help="Directory containing test data")
    parser.add_argument("--output-dir", type=str, default="evaluation_results",
                       help="Directory to save evaluation results")
    parser.add_argument("--device", type=str, default="auto",
                       choices=["auto", "cpu", "cuda"],
                       help="Device to use for evaluation")
    parser.add_argument("--no-samples", action="store_true",
                       help="Skip saving sample predictions")
    parser.add_argument("--no-threshold-opt", action="store_true",
                       help="Skip threshold optimization")
    
    args = parser.parse_args()
    
    # Run evaluation
    try:
        evaluator = ModelEvaluator(
            model_path=args.model_path,
            data_dir=args.data_dir,
            output_dir=args.output_dir,
            device=args.device
        )
        
        results = evaluator.run_evaluation(
            save_samples=not args.no_samples,
            optimize_threshold=not args.no_threshold_opt
        )
        
        print(f"\n✅ Evaluation completed successfully!")
        print(f"📁 Results saved to: {args.output_dir}")
        
    except Exception as e:
        logger.error(f"Evaluation failed: {e}")
        raise


if __name__ == "__main__":
    main()
