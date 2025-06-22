"""
Eyelid Classification Inference Interface

This module provides a simple interface for eyelid classification inference
that can be integrated into the feng_shui application.
"""

import torch
import torch.nn.functional as F
import numpy as np
from PIL import Image
import cv2
from pathlib import Path
import logging
from typing import Union, Dict, Tuple, Optional

# Import the eyelid classifier components
from .src.model import EyelidClassifier
from .src.data_preprocessing import EyelidPreprocessor
from .configs.config import Config

logger = logging.getLogger(__name__)


class EyelidInference:
    """
    Simple inference class for eyelid classification.
    
    This class provides an easy-to-use interface for classifying eyelid types
    (single-lid vs double-lid) from images.
    """
    
    def __init__(self, model_path: str = None, config: Config = None):
        """
        Initialize the inference system.
        
        Args:
            model_path: Path to the trained model checkpoint
            config: Configuration object (optional, will use default if None)
        """
        self.config = config or Config()
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # Initialize preprocessor
        self.preprocessor = EyelidPreprocessor(img_size=self.config.data.image_size)
        
        # Class mapping
        self.class_to_idx = {'single': 0, 'double': 1}
        self.idx_to_class = {0: 'single', 1: 'double'}
        
        # Load model if path provided
        self.model = None
        if model_path:
            self.load_model(model_path)
        else:
            # Try to find the best available checkpoint
            self._load_best_checkpoint()
    
    def _load_best_checkpoint(self):
        """Load the best available checkpoint automatically."""
        checkpoint_dir = Path(__file__).parent / "checkpoints"
        
        if not checkpoint_dir.exists():
            logger.warning("No checkpoints directory found")
            return
        
        # Look for checkpoint files
        checkpoint_files = list(checkpoint_dir.glob("*.ckpt"))
        
        if not checkpoint_files:
            logger.warning("No checkpoint files found")
            return
        
        # Try to find the best one (highest validation accuracy)
        best_checkpoint = None
        best_val_acc = 0.0
        
        for ckpt_file in checkpoint_files:
            filename = ckpt_file.name
            if "val_acc" in filename:
                try:
                    # Extract validation accuracy from filename
                    val_acc_str = filename.split("val_acc=")[1].split(".ckpt")[0]
                    val_acc = float(val_acc_str)
                    if val_acc > best_val_acc:
                        best_val_acc = val_acc
                        best_checkpoint = str(ckpt_file)
                except:
                    continue
        
        # If no validation accuracy in filename, just use the first one
        if best_checkpoint is None and checkpoint_files:
            best_checkpoint = str(checkpoint_files[0])
        
        if best_checkpoint:
            logger.info(f"Loading best checkpoint: {best_checkpoint}")
            self.load_model(best_checkpoint)
    
    def load_model(self, model_path: str):
        """
        Load a trained model from checkpoint.
        
        Args:
            model_path: Path to the model checkpoint
        """
        try:
            # Load the model
            self.model = EyelidClassifier.load_from_checkpoint(
                model_path,
                model_config=self.config.model,
                training_config=self.config.training,
                map_location=self.device
            )
            self.model.eval()
            self.model.to(self.device)
            
            logger.info(f"Model loaded successfully from {model_path}")
            logger.info(f"Using device: {self.device}")
            
        except Exception as e:
            logger.error(f"Error loading model from {model_path}: {e}")
            self.model = None
            raise
    
    def preprocess_image(self, image: Union[str, np.ndarray, Image.Image]) -> torch.Tensor:
        """
        Preprocess an image for inference.
        
        Args:
            image: Input image (file path, numpy array, or PIL Image)
            
        Returns:
            Preprocessed image tensor
        """
        # Load image if it's a path
        if isinstance(image, (str, Path)):
            image = Image.open(image).convert('RGB')
        elif isinstance(image, np.ndarray):
            # Convert BGR to RGB if needed
            if len(image.shape) == 3 and image.shape[2] == 3:
                image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            image = Image.fromarray(image)
        elif not isinstance(image, Image.Image):
            raise ValueError(f"Unsupported image type: {type(image)}")
        
        # Convert to numpy array
        image_np = np.array(image)
        
        # Apply preprocessing transforms
        transform = self.preprocessor.get_inference_transforms()
        transformed = transform(image=image_np)
        image_tensor = transformed['image']
        
        # Add batch dimension
        image_tensor = image_tensor.unsqueeze(0)
        
        return image_tensor
    
    def predict(self, image: Union[str, np.ndarray, Image.Image]) -> Dict[str, Union[str, float, Dict[str, float]]]:
        """
        Predict eyelid type for a single image.
        
        Args:
            image: Input image (file path, numpy array, or PIL Image)
            
        Returns:
            Dictionary containing prediction results
        """
        if self.model is None:
            raise RuntimeError("No model loaded. Please load a model first.")
        
        # Preprocess image
        image_tensor = self.preprocess_image(image)
        image_tensor = image_tensor.to(self.device)
        
        # Run inference
        with torch.no_grad():
            logits = self.model(image_tensor)
            probabilities = F.softmax(logits, dim=1)
            predicted_class_idx = torch.argmax(logits, dim=1).item()
        
        # Get results
        predicted_class = self.idx_to_class[predicted_class_idx]
        confidence = probabilities[0][predicted_class_idx].item()
        
        # Get all class probabilities
        class_probabilities = {
            self.idx_to_class[i]: probabilities[0][i].item()
            for i in range(len(self.idx_to_class))
        }
        
        return {
            'prediction': predicted_class,
            'confidence': confidence,
            'probabilities': class_probabilities
        }
    
    def predict_batch(self, images: list) -> list:
        """
        Predict eyelid types for a batch of images.
        
        Args:
            images: List of images (file paths, numpy arrays, or PIL Images)
            
        Returns:
            List of prediction dictionaries
        """
        if self.model is None:
            raise RuntimeError("No model loaded. Please load a model first.")
        
        results = []
        for image in images:
            try:
                result = self.predict(image)
                results.append(result)
            except Exception as e:
                logger.error(f"Error processing image: {e}")
                results.append({
                    'prediction': 'error',
                    'confidence': 0.0,
                    'probabilities': {'single': 0.0, 'double': 0.0},
                    'error': str(e)
                })
        
        return results


def predict_eyelid_type(image_path: str) -> str:
    """
    Simple function for eyelid type prediction.
    This function provides a simplified interface for the feng_shui application.
    
    Args:
        image_path: Path to the input image
        
    Returns:
        String describing the eyelid type
    """
    try:
        # Initialize inference
        inference = EyelidInference()
        
        # Get prediction
        result = inference.predict(image_path)
        
        # Format result for feng_shui application
        prediction = result['prediction']
        confidence = result['confidence']
        
        if prediction == 'single':
            return f"Hình dáng mắt: Mắt một mí (Độ tin cậy: {confidence:.2%})"
        elif prediction == 'double':
            return f"Hình dáng mắt: Mắt hai mí (Độ tin cậy: {confidence:.2%})"
        else:
            return "Hình dáng mắt: Không thể xác định"
            
    except Exception as e:
        logger.error(f"Error in eyelid prediction: {e}")
        return "Hình dáng mắt: Lỗi trong quá trình phân tích"


# Export the main classes and functions
__all__ = ['EyelidInference', 'predict_eyelid_type']
