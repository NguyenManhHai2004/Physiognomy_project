"""
Eye shape classification module.

Implements mathematical algorithms to classify eye shape as:
- Almond: Elongated, narrow eyes with pointed corners
- Round: Circular or oval eyes with wider appearance

Uses ellipse fitting, aspect ratio analysis, and eccentricity measurements.
"""

import numpy as np
from typing import Dict, Tuple, Optional
import logging
from dataclasses import dataclass
from pathlib import Path
import sys

# Add project root to path for config access
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

from .geometry_utils import GeometryUtils
from config.threshold_manager import ThresholdManager


@dataclass
class EyeShapeThresholds:
    """
    DEPRECATED: Legacy threshold configuration for eye shape classification.
    
    Use ThresholdManager for dynamic, environment-based configuration.
    This class is kept for backward compatibility.
    """
    almond_aspect_ratio_max: float = 0.6
    almond_eccentricity_min: float = 0.7
    round_aspect_ratio_min: float = 0.65
    round_eccentricity_max: float = 0.5


class EyeShapeClassifier:
    """
    Classifies eye shape as almond or round based on geometric analysis.
    
    Algorithm combines multiple geometric features:
    1. Aspect ratio (height/width) of eye bounding box
    2. Ellipse eccentricity when fitted to eye contour
    3. Corner sharpness analysis
    
    Now uses ThresholdManager for dynamic, environment-based configuration.
    """
    
    def __init__(self, 
                 thresholds: Optional[EyeShapeThresholds] = None,
                 threshold_manager: Optional[ThresholdManager] = None):
        """
        Initialize eye shape classifier.
        
        Args:
            thresholds: DEPRECATED - Legacy threshold configuration
            threshold_manager: ThresholdManager instance for dynamic config
        """
        self.logger = logging.getLogger(__name__)
        
        # Initialize configuration management
        if threshold_manager is not None:
            self.threshold_manager = threshold_manager
        elif thresholds is not None:
            # Legacy support - create ThresholdManager with custom values
            self.logger.warning("Using deprecated EyeShapeThresholds. Consider using ThresholdManager.")
            self.threshold_manager = ThresholdManager()
            # Override with legacy values
            legacy_config = {
                'almond_aspect_ratio_max': thresholds.almond_aspect_ratio_max,
                'almond_eccentricity_min': thresholds.almond_eccentricity_min,
                'round_aspect_ratio_min': thresholds.round_aspect_ratio_min,
                'round_eccentricity_max': thresholds.round_eccentricity_max
            }
            for key, value in legacy_config.items():
                self.threshold_manager.update_threshold(f'eye_shape.{key}', value)
        else:
            # Default: use current environment configuration
            self.threshold_manager = ThresholdManager()
        
        # Cache current thresholds for performance
        self._update_threshold_cache()
        
    def _update_threshold_cache(self):
        """Update cached thresholds from ThresholdManager."""
        self._thresholds = self.threshold_manager.get_eye_shape_thresholds()
        
    def reload_config(self):
        """Reload configuration from ThresholdManager."""
        self.threshold_manager.reload()
        self._update_threshold_cache()
        self.logger.info("Eye shape classifier configuration reloaded")
        
    def classify(self, left_eye_landmarks: np.ndarray, right_eye_landmarks: np.ndarray) -> Dict[str, any]:
        """
        Classify eye shape for both eyes.
        
        Args:
            left_eye_landmarks: Left eye landmark coordinates (N, 2)
            right_eye_landmarks: Right eye landmark coordinates (N, 2)
            
        Returns:
            Dictionary containing:
            - eye_shape: "almond" or "round"
            - confidence: Classification confidence score
            - features: Detailed feature measurements
            
        Raises:
            ValueError: If landmarks are invalid
        """
        try:
            # Validate inputs
            if not self._validate_landmarks(left_eye_landmarks, right_eye_landmarks):
                raise ValueError("Invalid eye landmarks provided")
            
            # Analyze each eye
            left_features = self._analyze_single_eye(left_eye_landmarks)
            right_features = self._analyze_single_eye(right_eye_landmarks)
            
            # Combine features from both eyes
            combined_features = self._combine_eye_features(left_features, right_features)
            
            # Make classification decision
            classification = self._classify_from_features(combined_features)
            
            return {
                "eye_shape": classification["shape"],
                "confidence": classification["confidence"],
                "features": {
                    "combined": combined_features,
                    "left_eye": left_features,
                    "right_eye": right_features
                }
            }
            
        except Exception as e:
            self.logger.error(f"Eye shape classification failed: {e}")
            return {
                "eye_shape": "unknown",
                "confidence": 0.0,
                "features": {}
            }
    
    def _analyze_single_eye(self, eye_landmarks: np.ndarray) -> Dict[str, float]:
        """
        Analyze geometric features of a single eye.
        
        Args:
            eye_landmarks: Eye landmark coordinates (N, 2)
            
        Returns:
            Dictionary of geometric features
        """
        features = {}
        
        try:
            # 1. Aspect ratio analysis
            features["aspect_ratio"] = GeometryUtils.compute_aspect_ratio(eye_landmarks)
            
            # 2. Ellipse fitting analysis
            major_axis, minor_axis, eccentricity = GeometryUtils.fit_ellipse(eye_landmarks)
            features["major_axis"] = major_axis
            features["minor_axis"] = minor_axis
            features["eccentricity"] = eccentricity
            features["ellipse_aspect_ratio"] = minor_axis / major_axis if major_axis > 0 else 0
            
            # 3. Eye corner analysis
            corners = self._extract_eye_corners(eye_landmarks)
            features.update(corners)
            
            # 4. Eye width and height measurements
            width, height = self._compute_eye_dimensions(eye_landmarks)
            features["width"] = width
            features["height"] = height
            features["geometric_aspect_ratio"] = height / width if width > 0 else 0
            
            # 5. Curvature analysis
            curvature = self._analyze_eye_curvature(eye_landmarks)
            features.update(curvature)
            
        except Exception as e:
            self.logger.warning(f"Feature extraction failed for single eye: {e}")
            # Return default features
            features = {
                "aspect_ratio": 0.5,
                "eccentricity": 0.5,
                "major_axis": 0,
                "minor_axis": 0,
                "width": 0,
                "height": 0
            }
            
        return features
    
    def _extract_eye_corners(self, eye_landmarks: np.ndarray) -> Dict[str, float]:
        """
        Extract and analyze eye corner characteristics.
        
        Args:
            eye_landmarks: Eye landmark coordinates
            
        Returns:
            Dictionary of corner-related features
        """
        try:
            # Find extreme points (assuming standard MediaPipe ordering)
            leftmost = eye_landmarks[np.argmin(eye_landmarks[:, 0])]
            rightmost = eye_landmarks[np.argmax(eye_landmarks[:, 0])]
            topmost = eye_landmarks[np.argmin(eye_landmarks[:, 1])]
            bottommost = eye_landmarks[np.argmax(eye_landmarks[:, 1])]
            
            # Calculate corner sharpness (how pointed the corners are)
            # Sharp corners indicate almond shape
            corner_sharpness = self._compute_corner_sharpness(eye_landmarks, leftmost, rightmost)
            
            return {
                "corner_sharpness": corner_sharpness,
                "horizontal_span": rightmost[0] - leftmost[0],
                "vertical_span": bottommost[1] - topmost[1]
            }
            
        except Exception:
            return {"corner_sharpness": 0.5, "horizontal_span": 0, "vertical_span": 0}
    
    def _compute_corner_sharpness(self, landmarks: np.ndarray, left_corner: np.ndarray, right_corner: np.ndarray) -> float:
        """
        Compute how sharp/pointed the eye corners are.
        
        Args:
            landmarks: All eye landmarks
            left_corner: Left corner coordinate
            right_corner: Right corner coordinate
            
        Returns:
            Sharpness score (higher = more pointed/almond-like)
        """
        try:
            # For each corner, analyze the angle formed by nearby points
            sharpness_scores = []
            
            for corner in [left_corner, right_corner]:
                # Find closest landmarks to this corner
                distances = np.sqrt(np.sum((landmarks - corner) ** 2, axis=1))
                closest_indices = np.argsort(distances)[1:4]  # Skip the corner itself
                
                if len(closest_indices) >= 2:
                    # Calculate angle at corner
                    p1 = landmarks[closest_indices[0]]
                    p2 = landmarks[closest_indices[1]]
                    
                    # Vectors from corner to nearby points
                    v1 = p1 - corner
                    v2 = p2 - corner
                    
                    # Calculate angle between vectors
                    cos_angle = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2))
                    angle = np.arccos(np.clip(cos_angle, -1, 1))
                    
                    # Sharper angles (smaller values) indicate almond shape
                    sharpness = 1.0 - (angle / np.pi)
                    sharpness_scores.append(sharpness)
            
            return np.mean(sharpness_scores) if sharpness_scores else 0.5
            
        except Exception:
            return 0.5
    
    def _compute_eye_dimensions(self, eye_landmarks: np.ndarray) -> Tuple[float, float]:
        """
        Compute eye width and height from landmarks.
        
        Args:
            eye_landmarks: Eye landmark coordinates
            
        Returns:
            Tuple of (width, height)
        """
        try:
            min_x, max_x = np.min(eye_landmarks[:, 0]), np.max(eye_landmarks[:, 0])
            min_y, max_y = np.min(eye_landmarks[:, 1]), np.max(eye_landmarks[:, 1])
            
            width = max_x - min_x
            height = max_y - min_y
            
            return width, height
            
        except Exception:
            return 0.0, 0.0
    
    def _analyze_eye_curvature(self, eye_landmarks: np.ndarray) -> Dict[str, float]:
        """
        Analyze curvature characteristics of eye shape.
        
        Args:
            eye_landmarks: Eye landmark coordinates
            
        Returns:
            Dictionary of curvature features
        """
        try:
            # Calculate curvature at key points along eye contour
            # Higher curvature = more rounded, lower = more almond-like
            
            # Sort landmarks by x-coordinate to get contour order
            sorted_indices = np.argsort(eye_landmarks[:, 0])
            sorted_landmarks = eye_landmarks[sorted_indices]
            
            curvatures = []
            
            # Calculate curvature at several points along the contour
            for i in range(1, len(sorted_landmarks) - 1):
                p1 = sorted_landmarks[i - 1]
                p2 = sorted_landmarks[i]
                p3 = sorted_landmarks[i + 1]
                
                # Calculate curvature using three-point method
                curvature = self._compute_three_point_curvature(p1, p2, p3)
                curvatures.append(curvature)
            
            mean_curvature = np.mean(curvatures) if curvatures else 0
            max_curvature = np.max(curvatures) if curvatures else 0
            
            return {
                "mean_curvature": mean_curvature,
                "max_curvature": max_curvature,
                "curvature_variance": np.var(curvatures) if curvatures else 0
            }
            
        except Exception:
            return {"mean_curvature": 0, "max_curvature": 0, "curvature_variance": 0}
    
    def _compute_three_point_curvature(self, p1: np.ndarray, p2: np.ndarray, p3: np.ndarray) -> float:
        """
        Compute curvature at point p2 using three consecutive points.
        
        Args:
            p1, p2, p3: Three consecutive points
            
        Returns:
            Curvature value
        """
        try:
            # Vector from p1 to p2
            v1 = p2 - p1
            # Vector from p2 to p3  
            v2 = p3 - p2
            
            # Calculate cross product magnitude (2D)
            cross_product = v1[0] * v2[1] - v1[1] * v2[0]
            
            # Calculate lengths
            len_v1 = np.linalg.norm(v1)
            len_v2 = np.linalg.norm(v2)
            
            if len_v1 * len_v2 == 0:
                return 0
                
            # Curvature formula
            curvature = abs(cross_product) / (len_v1 * len_v2)
            
            return curvature
            
        except Exception:
            return 0.0
    
    def _combine_eye_features(self, left_features: Dict[str, float], right_features: Dict[str, float]) -> Dict[str, float]:
        """
        Combine features from both eyes into unified measurements.
        
        Args:
            left_features: Left eye features
            right_features: Right eye features
            
        Returns:
            Combined feature dictionary
        """
        combined = {}
        
        # Average numerical features
        numerical_keys = ["aspect_ratio", "eccentricity", "corner_sharpness", "mean_curvature"]
        
        for key in numerical_keys:
            if key in left_features and key in right_features:
                combined[f"avg_{key}"] = (left_features[key] + right_features[key]) / 2
                combined[f"diff_{key}"] = abs(left_features[key] - right_features[key])
            
        # Symmetry analysis
        combined["symmetry_score"] = self._compute_symmetry_score(left_features, right_features)
        
        return combined
    
    def _compute_symmetry_score(self, left_features: Dict[str, float], right_features: Dict[str, float]) -> float:
        """
        Compute symmetry score between left and right eyes.
        
        Args:
            left_features: Left eye features
            right_features: Right eye features
            
        Returns:
            Symmetry score (0 = asymmetric, 1 = perfect symmetry)
        """
        try:
            differences = []
            
            key_features = ["aspect_ratio", "eccentricity", "corner_sharpness"]
            
            for key in key_features:
                if key in left_features and key in right_features:
                    # Normalize difference by average value
                    avg_val = (left_features[key] + right_features[key]) / 2
                    if avg_val > 0:
                        normalized_diff = abs(left_features[key] - right_features[key]) / avg_val
                        differences.append(normalized_diff)
            
            if differences:
                avg_difference = np.mean(differences)
                symmetry_score = max(0, 1 - avg_difference)
                return symmetry_score
            else:
                return 1.0
                
        except Exception:
            return 0.5
    
    def _classify_from_features(self, features: Dict[str, float]) -> Dict[str, any]:
        """
        Make final classification decision based on extracted features.
        
        Args:
            features: Combined feature measurements
            
        Returns:
            Classification result with confidence
        """
        try:            # Calculate individual feature scores
            scores = {}
            
            # Aspect ratio score (lower = more almond-like)
            if "avg_aspect_ratio" in features:
                aspect_ratio = features["avg_aspect_ratio"]
                if aspect_ratio <= self._thresholds['almond_aspect_ratio_max']:
                    scores["aspect_ratio"] = 1.0  # Almond
                elif aspect_ratio >= self._thresholds['round_aspect_ratio_min']:
                    scores["aspect_ratio"] = 0.0  # Round
                else:
                    # Linear interpolation in between
                    ratio = (aspect_ratio - self._thresholds['almond_aspect_ratio_max']) / \
                           (self._thresholds['round_aspect_ratio_min'] - self._thresholds['almond_aspect_ratio_max'])
                    scores["aspect_ratio"] = 1.0 - ratio
            
            # Eccentricity score (higher = more almond-like)
            if "avg_eccentricity" in features:
                eccentricity = features["avg_eccentricity"]
                if eccentricity >= self._thresholds['almond_eccentricity_min']:
                    scores["eccentricity"] = 1.0  # Almond
                elif eccentricity <= self._thresholds['round_eccentricity_max']:
                    scores["eccentricity"] = 0.0  # Round
                else:
                    # Linear interpolation
                    ratio = (eccentricity - self._thresholds['round_eccentricity_max']) / \
                           (self._thresholds['almond_eccentricity_min'] - self._thresholds['round_eccentricity_max'])
                    scores["eccentricity"] = ratio
            
            # Corner sharpness score (higher = more almond-like)
            if "avg_corner_sharpness" in features:
                sharpness = features["avg_corner_sharpness"]
                # Use corner_sharpness_threshold if available, otherwise use sharpness directly
                threshold = self._thresholds.get('corner_sharpness_threshold', 0.6)
                if sharpness >= threshold:
                    scores["corner_sharpness"] = 1.0  # Almond
                else:
                    scores["corner_sharpness"] = sharpness / threshold  # Normalized 0-1
            
            # Combine scores with weights
            weights = {
                "aspect_ratio": 0.4,
                "eccentricity": 0.4,
                "corner_sharpness": 0.2
            }
            
            weighted_score = 0.0
            total_weight = 0.0
            
            for feature, weight in weights.items():
                if feature in scores:
                    weighted_score += scores[feature] * weight
                    total_weight += weight
            
            if total_weight > 0:
                final_score = weighted_score / total_weight
            else:
                final_score = 0.5  # Default to uncertain
            
            # Make classification decision
            if final_score > 0.5:
                shape = "almond"
                confidence = final_score
            else:
                shape = "round"
                confidence = 1.0 - final_score
            
            return {
                "shape": shape,
                "confidence": confidence,
                "individual_scores": scores,
                "final_score": final_score
            }
            
        except Exception as e:
            self.logger.error(f"Classification decision failed: {e}")
            return {
                "shape": "unknown",
                "confidence": 0.0,
                "individual_scores": {},
                "final_score": 0.5
            }
    
    def _validate_landmarks(self, left_eye: np.ndarray, right_eye: np.ndarray) -> bool:
        """
        Validate eye landmark inputs.
        
        Args:
            left_eye: Left eye landmarks
            right_eye: Right eye landmarks
            
        Returns:
            True if valid, False otherwise
        """
        for eye_landmarks in [left_eye, right_eye]:
            if not GeometryUtils.validate_landmarks(eye_landmarks, required_points=5):
                return False
                
            if eye_landmarks.shape[1] < 2:
                return False
                
        return True
