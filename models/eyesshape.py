"""
Eyes Analysis Service - Combined Module 1 & 2

This module provides comprehensive eye analysis functionality combining:
- Module 1: Eye Geometry Analysis (eye_direction, eye_shape, eye_spacing)
- Module 2: Eyelid Classification (eyelid_type)

Returns structured JSON response with all 4 key attributes.
"""

import logging
import json
from pathlib import Path
from typing import Dict, Any, Optional

# Import Module 1: Eye Geometry Analysis
try:
    from .eyes_service.module1_eye_geometry.src.inference import EyeGeometryAnalyzer
    EYE_GEOMETRY_AVAILABLE = True
except ImportError as e:
    logging.warning(f"Eye geometry analyzer not available: {e}")
    EYE_GEOMETRY_AVAILABLE = False

# Import Module 2: Eyelid Classification
try:
    from .eyes_service.module2_eyelid_classification.inference import EyelidInference
    EYELID_CLASSIFIER_AVAILABLE = True
except ImportError as e:
    logging.warning(f"Eyelid classifier not available: {e}")
    EYELID_CLASSIFIER_AVAILABLE = False


class EyesAnalysisService:
    """Combined eyes analysis service for both geometry and eyelid classification"""
    
    def __init__(self):
        """Initialize the combined service"""
        self.eye_geometry_analyzer = None
        self.eyelid_classifier = None
        
        # Initialize eye geometry analyzer (Module 1)
        if EYE_GEOMETRY_AVAILABLE:
            try:
                self.eye_geometry_analyzer = EyeGeometryAnalyzer()
                logging.info("Eye geometry analyzer initialized successfully")
            except Exception as e:
                logging.error(f"Failed to initialize eye geometry analyzer: {e}")
                self.eye_geometry_analyzer = None
          # Initialize eyelid classifier (Module 2)
        if EYELID_CLASSIFIER_AVAILABLE:
            try:
                # Try to initialize with automatic checkpoint loading
                self.eyelid_classifier = EyelidInference()
                
                # If no model was loaded automatically, try to load the available checkpoint
                if self.eyelid_classifier.model is None:
                    checkpoint_path = Path(__file__).parent / "eyes_service" / "module2_eyelid_classification" / "checkpoints"
                    if checkpoint_path.exists():
                        checkpoint_files = list(checkpoint_path.glob("*.ckpt"))
                        if checkpoint_files:
                            # Load the first available checkpoint
                            best_checkpoint = checkpoint_files[0]
                            logging.info(f"Loading checkpoint: {best_checkpoint.name}")
                            self.eyelid_classifier.load_model(str(best_checkpoint))
                
                if self.eyelid_classifier.model is not None:
                    logging.info("Eyelid classifier initialized successfully")
                else:
                    logging.warning("Eyelid classifier initialized but no model loaded")
                    
            except Exception as e:
                logging.error(f"Failed to initialize eyelid classifier: {e}")
                self.eyelid_classifier = None
    
    def analyze_eyes(self, image_path: str) -> Dict[str, Any]:
        """
        Perform complete eye analysis combining both modules
        
        Args:
            image_path: Path to the input image
            
        Returns:
            Dictionary with 4 key attributes:
            - eye_direction: from Module 1
            - eye_shape: from Module 1  
            - eye_spacing: from Module 1
            - eyelid_type: from Module 2
        """
        result = {
            "eye_direction": None,
            "eye_shape": None,
            "eye_spacing": None,
            "eyelid_type": None
        }
        
        # Module 1: Eye Geometry Analysis
        if self.eye_geometry_analyzer is not None:
            try:
                geometry_result = self.eye_geometry_analyzer.analyze_image(image_path)
                
                # Extract the 3 attributes from Module 1
                result["eye_direction"] = geometry_result.get("eye_direction")
                result["eye_shape"] = geometry_result.get("eye_shape") 
                result["eye_spacing"] = geometry_result.get("eye_spacing")
                
            except Exception as e:
                logging.error(f"Eye geometry analysis failed: {e}")
        
        # Module 2: Eyelid Classification
        if self.eyelid_classifier is not None:
            try:
                eyelid_result = self.eyelid_classifier.predict(image_path)
                
                # Convert the prediction to standard format
                # Module 2 returns: {'prediction': 'single' or 'double', ...}
                prediction = eyelid_result.get('prediction', '')
                if prediction == 'single':
                    result["eyelid_type"] = "single_lid"
                elif prediction == 'double':
                    result["eyelid_type"] = "double_lid"
                
            except Exception as e:
                logging.error(f"Eyelid classification failed: {e}")
        
        return result


# Global service instance
_eyes_service = None

def get_eyes_service() -> EyesAnalysisService:
    """Get or create the global eyes service instance"""
    global _eyes_service
    if _eyes_service is None:
        _eyes_service = EyesAnalysisService()
    return _eyes_service


def predict_eyesshape(image_path: str) -> Dict[str, Any]:
    """
    Predict comprehensive eye characteristics from an image.
    
    This function combines both Module 1 (eye geometry) and Module 2 (eyelid classification)
    to provide a complete analysis of eye characteristics.
    
    Args:
        image_path: Path to the input image
        
    Returns:
        Dictionary containing 4 key attributes:
        - eye_direction: Direction/orientation of eyes (from Module 1)
        - eye_shape: Overall shape of the eyes (from Module 1)
        - eye_spacing: Spacing between the eyes (from Module 1)  
        - eyelid_type: Type of eyelid - single_lid/double_lid (from Module 2)
    """
    try:
        service = get_eyes_service()
        result = service.analyze_eyes(image_path)
        return result
    except Exception as e:
        logging.error(f"Error in comprehensive eye analysis: {e}")
        return {
            "eye_direction": None,
            "eye_shape": None,
            "eye_spacing": None,
            "eyelid_type": None
        }

