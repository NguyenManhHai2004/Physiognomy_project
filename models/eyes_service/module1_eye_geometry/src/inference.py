"""
Main inference pipeline for eye geometry analysis.

Orchestrates the complete analysis workflow:
1. Landmark extraction using MediaPipe
2. Eye shape classification 
3. Eye direction classification
4. Eye spacing classification
5. Result combination and formatting
"""

import numpy as np
import json
import logging
from typing import Dict, Optional, Union
from pathlib import Path
import time
from dataclasses import dataclass, asdict
import sys

# Add project root to path for config access
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

from .landmark_extractor import LandmarkExtractor
from .eye_direction import AdvancedEyeDirectionClassifier
from .eye_spacing import EyeSpacingClassifier, EyeSpacingThresholds
from .eye_size import EyeSizeClassifier, EyeSizeThresholds
from config.threshold_manager import ThresholdManager


@dataclass
class AnalysisConfig:
    """
    DEPRECATED: Legacy configuration for eye geometry analysis.
    
    Use ThresholdManager for dynamic, environment-based configuration.
    This class is kept for backward compatibility.
    """
    # MediaPipe settings
    max_num_faces: int = 1
    min_detection_confidence: float = 0.5
    min_tracking_confidence: float = 0.5
    
    # Debug settings
    debug: bool = False
    save_debug_images: bool = False
    debug_output_dir: str = "./debug_output"
    
    # Threshold overrides (DEPRECATED)
    direction_thresholds: Optional[Dict] = None
    spacing_thresholds: Optional[EyeSpacingThresholds] = None


class EyeGeometryAnalyzer:
    """
    Main class for comprehensive eye geometry analysis.
    
    Combines all geometric analysis modules to provide unified eye feature extraction.
    Now uses ThresholdManager for dynamic, environment-based configuration.
    """
    
    def __init__(self, 
                 config: Optional[AnalysisConfig] = None,
                 threshold_manager: Optional[ThresholdManager] = None):
        """
        Initialize the eye geometry analyzer.
        
        Args:
            config: DEPRECATED - Legacy analysis configuration  
            threshold_manager: ThresholdManager instance for dynamic config
        """        # Handle legacy config
        if config is not None:
            self.config = config
            self.logger = self._setup_logging()
            self.logger.warning("Using deprecated AnalysisConfig. Consider using ThresholdManager.")
        else:
            self.config = AnalysisConfig()
            self.logger = self._setup_logging()
        
        # Initialize configuration management
        if threshold_manager is not None:
            self.threshold_manager = threshold_manager
        else:
            self.threshold_manager = ThresholdManager()
        
        # Get general config for MediaPipe and debug settings
        general_config = self.threshold_manager.get_general_config()
        
        # Initialize components
        try:
            self.landmark_extractor = LandmarkExtractor(
                max_num_faces=self.config.max_num_faces,
                min_detection_confidence=general_config.get('min_detection_confidence', 
                                                          self.config.min_detection_confidence),
                min_tracking_confidence=general_config.get('min_tracking_confidence',
                                                         self.config.min_tracking_confidence)
            )
              # Initialize classifiers with shared threshold manager
            self.direction_classifier = AdvancedEyeDirectionClassifier(
                threshold_manager=self.threshold_manager
            )
            self.spacing_classifier = EyeSpacingClassifier(
                thresholds=self.config.spacing_thresholds,
                threshold_manager=self.threshold_manager
            )
            # Add eye size classifier for accurate size classification (small/medium/big)
            self.size_classifier = EyeSizeClassifier(
                threshold_manager=self.threshold_manager
            )
            
            self.logger.info("Eye geometry analyzer initialized successfully")
            self.logger.info(f"Configuration: {self.threshold_manager.get_configuration_info()}")
            
        except Exception as e:
            self.logger.error(f"Failed to initialize analyzer: {e}")
            raise
        
        # Create debug output directory if needed
        debug_enabled = general_config.get('debug', self.config.debug)
        save_debug = general_config.get('save_debug_images', self.config.save_debug_images)
        if debug_enabled and save_debug:
            Path(self.config.debug_output_dir).mkdir(parents=True, exist_ok=True)
        
        # Performance tracking
        self.last_analysis_time = None
        self.total_analyses = 0
        
    def reload_config(self):
        """Reload configuration for all components."""
        self.threshold_manager.reload()
        self.direction_classifier.reload_config()
        self.spacing_classifier.reload_config()
        self.size_classifier.reload_config()  # Add size classifier reload
        self.logger.info("All configurations reloaded")
        
    def analyze_image(self, image_path: Union[str, Path]) -> Dict[str, any]:
        """
        Analyze eye geometry from image file.
        
        Args:
            image_path: Path to image file
            
        Returns:
            Dictionary containing analysis results:
            {
                "eye_size": "small|medium|big",
                "eye_direction": "upturn|downturn|neutral",
                "eye_spacing": "close-set|wide-set|neutral-set",
                "confidence_scores": {...},
                "processing_time": float,
                "metadata": {...}
            }
        """
        start_time = time.time()
        
        try:
            self.logger.info(f"Analyzing image: {image_path}")
            
            # Extract landmarks
            extraction_result = self.landmark_extractor.extract_from_image(image_path)
            if extraction_result is None:
                return self._create_error_result("Landmark extraction failed")
            
            face_landmarks, left_eye_landmarks, right_eye_landmarks, original_image = extraction_result
            
            # Perform analysis
            result = self._analyze_landmarks(
                face_landmarks, left_eye_landmarks, right_eye_landmarks, 
                original_image, Path(image_path).name
            )
            
            # Add processing time
            processing_time = time.time() - start_time
            result["processing_time"] = processing_time
            self.last_analysis_time = processing_time
            self.total_analyses += 1
            
            self.logger.info(f"Analysis completed in {processing_time:.3f}s")
            
            return result
            
        except Exception as e:
            self.logger.error(f"Image analysis failed: {e}")
            return self._create_error_result(f"Analysis failed: {e}")
    
    def analyze_array(self, image_array: np.ndarray) -> Dict[str, any]:
        """
        Analyze eye geometry from image array.
        
        Args:
            image_array: Image as numpy array (BGR format)
            
        Returns:
            Dictionary containing analysis results
        """
        start_time = time.time()
        
        try:
            self.logger.info("Analyzing image array")
            
            # Extract landmarks
            extraction_result = self.landmark_extractor.extract_from_array(image_array)
            if extraction_result is None:
                return self._create_error_result("Landmark extraction failed")
            
            face_landmarks, left_eye_landmarks, right_eye_landmarks, original_image = extraction_result
            
            # Perform analysis
            result = self._analyze_landmarks(
                face_landmarks, left_eye_landmarks, right_eye_landmarks, 
                original_image, "array_input"
            )
            
            # Add processing time
            processing_time = time.time() - start_time
            result["processing_time"] = processing_time
            self.last_analysis_time = processing_time
            self.total_analyses += 1
            
            return result
            
        except Exception as e:
            self.logger.error(f"Array analysis failed: {e}")
            return self._create_error_result(f"Analysis failed: {e}")
    
    def analyze_landmarks(self, face_landmarks: np.ndarray, 
                         left_eye_landmarks: np.ndarray, 
                         right_eye_landmarks: np.ndarray) -> Dict[str, any]:
        """
        Analyze eye geometry from pre-extracted landmarks.
        
        Args:
            face_landmarks: Full face landmarks array
            left_eye_landmarks: Left eye landmarks array
            right_eye_landmarks: Right eye landmarks array
            
        Returns:
            Dictionary containing analysis results
        """
        start_time = time.time()
        
        try:
            result = self._analyze_landmarks(
                face_landmarks, left_eye_landmarks, right_eye_landmarks, 
                None, "landmark_input"
            )
            
            processing_time = time.time() - start_time
            result["processing_time"] = processing_time
            
            return result
            
        except Exception as e:
            self.logger.error(f"Landmark analysis failed: {e}")
            return self._create_error_result(f"Analysis failed: {e}")
    
    def _analyze_landmarks(self, face_landmarks: np.ndarray,
                          left_eye_landmarks: np.ndarray,
                          right_eye_landmarks: np.ndarray,
                          original_image: Optional[np.ndarray],
                          image_name: str) -> Dict[str, any]:
        """
        Core analysis method using extracted landmarks.
        
        Args:
            face_landmarks: Full face landmarks
            left_eye_landmarks: Left eye landmarks
            right_eye_landmarks: Right eye landmarks
            original_image: Original image for debugging (optional)
            image_name: Name for debugging
            
        Returns:
            Complete analysis results
        """
        try:
            # Perform individual analyses
            direction_result = self.direction_classifier.classify(
                left_eye_landmarks, right_eye_landmarks, face_landmarks
            )
            spacing_result = self.spacing_classifier.classify(
                left_eye_landmarks, right_eye_landmarks, face_landmarks
            )
            
            # Eye size classification for accurate size assessment
            size_result = self.size_classifier.classify_both_eyes(
                left_eye_landmarks, right_eye_landmarks, face_landmarks
            )
            
            # Combine results - use eye_size classification
            combined_result = {
                "eye_size": size_result["eye_size"],  # Use size classification
                "eye_direction": direction_result["eye_direction"],
                "eye_spacing": spacing_result["eye_spacing"],
                "confidence_scores": {
                    "eye_size": size_result["confidence"],  # Size confidence
                    "eye_direction": direction_result["confidence"],
                    "eye_spacing": spacing_result["confidence"],
                    "overall": self._compute_overall_confidence([
                        size_result["confidence"],  # Use size confidence
                        direction_result["confidence"],
                        spacing_result["confidence"]
                    ])
                },
                "detailed_analysis": {
                    "size": size_result,    # Detailed size analysis
                    "direction": direction_result,
                    "spacing": spacing_result
                },
                "metadata": {
                    "image_name": image_name,
                    "landmark_count": len(face_landmarks),
                    "left_eye_landmarks": len(left_eye_landmarks),
                    "right_eye_landmarks": len(right_eye_landmarks),
                    "analyzer_version": "1.0.0"
                }
            }
            
            # Debug visualization if enabled
            if self.config.debug and original_image is not None:
                self._save_debug_visualization(
                    original_image, face_landmarks, left_eye_landmarks, 
                    right_eye_landmarks, combined_result, image_name
                )
            
            return combined_result
            
        except Exception as e:
            self.logger.error(f"Landmark analysis failed: {e}")
            return self._create_error_result(f"Analysis failed: {e}")
    
    def _compute_overall_confidence(self, individual_confidences: list) -> float:
        """
        Compute overall confidence score from individual confidences.
        
        Args:
            individual_confidences: List of confidence scores
            
        Returns:
            Overall confidence score
        """
        try:
            # Remove any invalid confidences
            valid_confidences = [c for c in individual_confidences if 0 <= c <= 1]
            
            if not valid_confidences:
                return 0.0
            
            # Use harmonic mean for conservative estimate
            # (penalizes low individual confidences more than arithmetic mean)
            harmonic_mean = len(valid_confidences) / sum(1/c if c > 0 else float('inf') for c in valid_confidences)
            
            return min(1.0, harmonic_mean)
            
        except Exception:
            return 0.0
    
    def _save_debug_visualization(self, image: np.ndarray,
                                 face_landmarks: np.ndarray,
                                 left_eye_landmarks: np.ndarray,
                                 right_eye_landmarks: np.ndarray,
                                 analysis_result: Dict[str, any],
                                 image_name: str):
        """
        Save debug visualization with landmarks and analysis results.
        
        Args:
            image: Original image
            face_landmarks: Face landmarks
            left_eye_landmarks: Left eye landmarks
            right_eye_landmarks: Right eye landmarks
            analysis_result: Analysis results
            image_name: Image name for file naming
        """
        try:
            if not self.config.save_debug_images:
                return
                
            # Create visualization
            vis_image = self.landmark_extractor.visualize_landmarks(
                image, face_landmarks, left_eye_landmarks, right_eye_landmarks
            )
            
            # Add text annotations
            vis_image = self._add_text_annotations(vis_image, analysis_result)
            
            # Save visualization
            debug_filename = f"debug_{image_name}_{int(time.time())}.jpg"
            debug_path = Path(self.config.debug_output_dir) / debug_filename
            
            import cv2
            cv2.imwrite(str(debug_path), vis_image)
            
            # Save analysis results as JSON
            json_filename = f"analysis_{image_name}_{int(time.time())}.json"
            json_path = Path(self.config.debug_output_dir) / json_filename
            
            with open(json_path, 'w') as f:
                json.dump(analysis_result, f, indent=2, default=str)
                
            self.logger.debug(f"Debug files saved: {debug_path}, {json_path}")
            
        except Exception as e:
            self.logger.warning(f"Debug visualization save failed: {e}")
    
    def _add_text_annotations(self, image: np.ndarray, analysis_result: Dict[str, any]) -> np.ndarray:
        """
        Add text annotations to visualization image.
        
        Args:
            image: Image to annotate
            analysis_result: Analysis results
            
        Returns:
            Annotated image
        """
        try:
            import cv2
            
            annotated = image.copy()
            
            # Define text properties
            font = cv2.FONT_HERSHEY_SIMPLEX
            font_scale = 0.6
            thickness = 2
            color = (255, 255, 255)  # White text
            bg_color = (0, 0, 0)     # Black background
            
            # Prepare text lines
            lines = [
                f"Size: {analysis_result['eye_size']}",
                f"Direction: {analysis_result['eye_direction']}",
                f"Spacing: {analysis_result['eye_spacing']}",
                f"Confidence: {analysis_result['confidence_scores']['overall']:.2f}"
            ]
            
            # Add text with background
            y_offset = 30
            for i, line in enumerate(lines):
                y = y_offset + i * 25
                
                # Get text size
                (text_width, text_height), _ = cv2.getTextSize(line, font, font_scale, thickness)
                
                # Draw background rectangle
                cv2.rectangle(annotated, (10, y - text_height - 5), 
                             (15 + text_width, y + 5), bg_color, -1)
                
                # Draw text
                cv2.putText(annotated, line, (12, y), font, font_scale, color, thickness)
            
            return annotated
            
        except Exception as e:
            self.logger.warning(f"Text annotation failed: {e}")
            return image
    
    def _create_error_result(self, error_message: str) -> Dict[str, any]:
        """
        Create standardized error result.
        
        Args:
            error_message: Error description
            
        Returns:
            Error result dictionary
        """
        return {
            "eye_size": "unknown",
            "eye_direction": "unknown", 
            "eye_spacing": "unknown",
            "confidence_scores": {
                "eye_size": 0.0,
                "eye_direction": 0.0,
                "eye_spacing": 0.0,
                "overall": 0.0
            },
            "error": error_message,
            "processing_time": 0.0,
            "metadata": {
                "analyzer_version": "1.0.0",
                "status": "error"
            }
        }
    
    def _setup_logging(self) -> logging.Logger:
        """Set up logging for the analyzer."""
        logger = logging.getLogger(__name__)
        
        if not logger.handlers:
            handler = logging.StreamHandler()
            formatter = logging.Formatter(
                '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
            )
            handler.setFormatter(formatter)
            logger.addHandler(handler)
            
        if self.config.debug:
            logger.setLevel(logging.DEBUG)
        else:
            logger.setLevel(logging.INFO)
            
        return logger
    
    def get_performance_stats(self) -> Dict[str, any]:
        """
        Get performance statistics.
        
        Returns:
            Performance statistics dictionary
        """
        return {
            "total_analyses": self.total_analyses,
            "last_analysis_time": self.last_analysis_time,
            "average_time": self.last_analysis_time if self.total_analyses <= 1 else None
        }
    
    def cleanup(self):
        """Clean up resources."""
        try:
            if hasattr(self, 'landmark_extractor'):
                self.landmark_extractor.cleanup()
            self.logger.info("Analyzer cleanup completed")
        except Exception as e:
            self.logger.warning(f"Cleanup warning: {e}")


# Convenience function for quick analysis
def analyze_eye_geometry(image_path: Union[str, Path], 
                        config: Optional[AnalysisConfig] = None) -> Dict[str, any]:
    """
    Convenience function for one-shot eye geometry analysis.
    
    Args:
        image_path: Path to image file
        config: Optional configuration
        
    Returns:
        Analysis results dictionary
    """
    analyzer = EyeGeometryAnalyzer(config)
    try:
        return analyzer.analyze_image(image_path)
    finally:
        analyzer.cleanup()
