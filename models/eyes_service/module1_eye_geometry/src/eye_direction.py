"""
Eye direction classification module.

Implements algorithms to classify eye direction as:
- Upturn: Eyes tilted upward at outer corners
- Downturn: Eyes tilted downward at outer corners  
- Neutral: Horizontal or minimal tilt

Uses robust angle computation with head tilt normalization.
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
class EyeDirectionThresholds:
    """
    DEPRECATED: Legacy threshold configuration for eye direction classification.
    
    Use ThresholdManager for dynamic, environment-based configuration.
    This class is kept for backward compatibility.
    """
    upturn_angle_min: float = 5.0      # degrees
    downturn_angle_max: float = -5.0   # degrees
    neutral_tolerance: float = 2.0     # degrees for neutral range


class EyeDirectionClassifier:
    """
    Classifies eye direction based on tilt angle analysis.
    
    Algorithm:
    1. Extract inner and outer eye corners from landmarks
    2. Compute tilt angle using atan2 for robustness
    3. Normalize for head tilt using face reference points
    4. Classify based on angle thresholds
    
    Now uses ThresholdManager for dynamic, environment-based configuration.
    """
    
    def __init__(self, 
                 thresholds: Optional[EyeDirectionThresholds] = None,
                 threshold_manager: Optional[ThresholdManager] = None):
        """
        Initialize eye direction classifier.
        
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
            self.logger.warning("Using deprecated EyeDirectionThresholds. Consider using ThresholdManager.")
            self.threshold_manager = ThresholdManager()
            # Override with legacy values
            legacy_config = {
                'upturn_angle_min': thresholds.upturn_angle_min,
                'downturn_angle_max': thresholds.downturn_angle_max,
                'neutral_tolerance': thresholds.neutral_tolerance
            }
            for key, value in legacy_config.items():
                self.threshold_manager.update_threshold(f'eye_direction.{key}', value)
        else:
            # Default: use current environment configuration
            self.threshold_manager = ThresholdManager()
        
        # Cache current thresholds for performance
        self._update_threshold_cache()
        
    def _update_threshold_cache(self):
        """Update cached thresholds from ThresholdManager."""
        self._thresholds = self.threshold_manager.get_eye_direction_thresholds()
        
    def reload_config(self):
        """Reload configuration from ThresholdManager."""
        self.threshold_manager.reload()
        self._update_threshold_cache()
        self.logger.info("Eye direction classifier configuration reloaded")
        
    def classify(self, left_eye_landmarks: np.ndarray, right_eye_landmarks: np.ndarray, 
                face_landmarks: Optional[np.ndarray] = None) -> Dict[str, any]:
        """
        Classify eye direction for both eyes.
        
        Args:
            left_eye_landmarks: Left eye landmark coordinates (N, 2)
            right_eye_landmarks: Right eye landmark coordinates (N, 2)
            face_landmarks: Full face landmarks for head tilt normalization
            
        Returns:
            Dictionary containing:
            - eye_direction: "upturn", "downturn", or "neutral"
            - confidence: Classification confidence score
            - measurements: Detailed angle measurements
            
        Raises:
            ValueError: If landmarks are invalid
        """
        try:
            # Validate inputs
            if not self._validate_landmarks(left_eye_landmarks, right_eye_landmarks):
                raise ValueError("Invalid eye landmarks provided")
            
            # Compute face tilt for normalization
            face_tilt = self._compute_face_tilt(face_landmarks, left_eye_landmarks, right_eye_landmarks)
            
            # Analyze each eye direction
            left_analysis = self._analyze_single_eye_direction(left_eye_landmarks, face_tilt, "left")
            right_analysis = self._analyze_single_eye_direction(right_eye_landmarks, face_tilt, "right")
            
            # Combine analysis from both eyes
            combined_analysis = self._combine_eye_directions(left_analysis, right_analysis)
            
            # Make final classification
            classification = self._classify_from_angles(combined_analysis)
            
            return {
                "eye_direction": classification["direction"],
                "confidence": classification["confidence"],
                "measurements": {
                    "combined": combined_analysis,
                    "left_eye": left_analysis,
                    "right_eye": right_analysis,
                    "face_tilt": face_tilt
                }
            }
            
        except Exception as e:
            self.logger.error(f"Eye direction classification failed: {e}")
            return {
                "eye_direction": "unknown",
                "confidence": 0.0,
                "measurements": {}
            }
    
    def _analyze_single_eye_direction(self, eye_landmarks: np.ndarray, face_tilt: float, eye_side: str) -> Dict[str, float]:
        """
        Analyze direction of a single eye.
        
        Args:
            eye_landmarks: Eye landmark coordinates
            face_tilt: Face tilt angle for normalization
            eye_side: "left" or "right" for proper corner identification
            
        Returns:
            Dictionary of direction measurements
        """
        measurements = {}
        
        try:
            # Extract eye corners
            inner_corner, outer_corner = self._extract_eye_corners(eye_landmarks, eye_side)
            
            # Compute raw tilt angle
            raw_angle = GeometryUtils.compute_angle(inner_corner, outer_corner)
            
            # Normalize for face tilt
            normalized_angle = GeometryUtils.normalize_angle(raw_angle, face_tilt)
            
            # Additional robustness: use multiple point pairs
            robust_angles = self._compute_robust_angles(eye_landmarks, face_tilt)
            
            measurements.update({
                "inner_corner": inner_corner.tolist(),
                "outer_corner": outer_corner.tolist(),
                "raw_angle": raw_angle,
                "normalized_angle": normalized_angle,
                "robust_angles": robust_angles,
                "mean_robust_angle": np.mean(robust_angles) if robust_angles else normalized_angle
            })
            
        except Exception as e:
            self.logger.warning(f"Single eye direction analysis failed: {e}")
            measurements = {
                "raw_angle": 0.0,
                "normalized_angle": 0.0,
                "mean_robust_angle": 0.0
            }
            
        return measurements
    
    def _extract_eye_corners(self, eye_landmarks: np.ndarray, eye_side: str) -> Tuple[np.ndarray, np.ndarray]:
        """
        Extract inner and outer eye corners from landmarks.
        
        Args:
            eye_landmarks: Eye landmark coordinates
            eye_side: "left" or "right" eye
            
        Returns:
            Tuple of (inner_corner, outer_corner) coordinates
        """
        try:
            # Find extreme x-coordinates
            leftmost_idx = np.argmin(eye_landmarks[:, 0])
            rightmost_idx = np.argmax(eye_landmarks[:, 0])
            
            leftmost = eye_landmarks[leftmost_idx]
            rightmost = eye_landmarks[rightmost_idx]
            
            # Assign corners based on eye side
            if eye_side == "left":
                # For left eye: inner corner is rightmost, outer is leftmost
                inner_corner = rightmost
                outer_corner = leftmost
            else:
                # For right eye: inner corner is leftmost, outer is rightmost
                inner_corner = leftmost
                outer_corner = rightmost
                
            return inner_corner, outer_corner
            
        except Exception as e:
            self.logger.warning(f"Corner extraction failed: {e}")
            # Return default corners
            centroid = GeometryUtils.compute_centroid(eye_landmarks)
            return centroid, centroid
    
    def _compute_robust_angles(self, eye_landmarks: np.ndarray, face_tilt: float) -> list:
        """
        Compute multiple angle measurements for robustness.
        
        Args:
            eye_landmarks: Eye landmark coordinates
            face_tilt: Face tilt for normalization
            
        Returns:
            List of normalized angle measurements
        """
        angles = []
        
        try:
            # Method 1: Top and bottom eye points
            top_idx = np.argmin(eye_landmarks[:, 1])
            bottom_idx = np.argmax(eye_landmarks[:, 1])
            
            if top_idx != bottom_idx:
                top_point = eye_landmarks[top_idx]
                bottom_point = eye_landmarks[bottom_idx]
                
                # Find corresponding horizontal points
                left_at_top_y = self._find_point_at_y(eye_landmarks, top_point[1], "left")
                right_at_top_y = self._find_point_at_y(eye_landmarks, top_point[1], "right")
                
                if left_at_top_y is not None and right_at_top_y is not None:
                    angle = GeometryUtils.compute_angle(left_at_top_y, right_at_top_y)
                    normalized = GeometryUtils.normalize_angle(angle, face_tilt)
                    angles.append(normalized)
            
            # Method 2: Quartile points along eye width
            sorted_x_indices = np.argsort(eye_landmarks[:, 0])
            n_points = len(sorted_x_indices)
            
            if n_points >= 4:
                q1_idx = sorted_x_indices[n_points // 4]
                q3_idx = sorted_x_indices[3 * n_points // 4]
                
                q1_point = eye_landmarks[q1_idx]
                q3_point = eye_landmarks[q3_idx]
                
                angle = GeometryUtils.compute_angle(q1_point, q3_point)
                normalized = GeometryUtils.normalize_angle(angle, face_tilt)
                angles.append(normalized)
            
            # Method 3: Linear regression on eye contour
            regression_angle = self._compute_regression_angle(eye_landmarks, face_tilt)
            if regression_angle is not None:
                angles.append(regression_angle)
                
        except Exception as e:
            self.logger.debug(f"Robust angle computation warning: {e}")
            
        return angles
    
    def _find_point_at_y(self, landmarks: np.ndarray, y_coord: float, side: str) -> Optional[np.ndarray]:
        """
        Find point on specified side at given y-coordinate.
        
        Args:
            landmarks: Eye landmark coordinates
            y_coord: Target y-coordinate
            side: "left" or "right"
            
        Returns:
            Point coordinates or None if not found
        """
        try:
            # Find points close to target y-coordinate
            y_tolerance = np.std(landmarks[:, 1]) * 0.1  # Adaptive tolerance
            close_points = landmarks[np.abs(landmarks[:, 1] - y_coord) <= y_tolerance]
            
            if len(close_points) == 0:
                return None
                
            if side == "left":
                return close_points[np.argmin(close_points[:, 0])]
            else:
                return close_points[np.argmax(close_points[:, 0])]
                
        except Exception:
            return None
    
    def _compute_regression_angle(self, landmarks: np.ndarray, face_tilt: float) -> Optional[float]:
        """
        Compute eye angle using linear regression on landmark points.
        
        Args:
            landmarks: Eye landmark coordinates
            face_tilt: Face tilt for normalization
            
        Returns:
            Regression-based angle or None if computation fails
        """
        try:
            # Perform linear regression: y = mx + b
            x_coords = landmarks[:, 0]
            y_coords = landmarks[:, 1]
            
            # Use numpy's polyfit for linear regression
            coeffs = np.polyfit(x_coords, y_coords, 1)
            slope = coeffs[0]
            
            # Convert slope to angle
            angle_rad = np.arctan(slope)
            angle_deg = np.degrees(angle_rad)
            
            # Normalize for face tilt
            normalized_angle = GeometryUtils.normalize_angle(angle_deg, face_tilt)
            
            return normalized_angle
            
        except Exception:
            return None
    
    def _compute_face_tilt(self, face_landmarks: Optional[np.ndarray], 
                          left_eye_landmarks: np.ndarray, right_eye_landmarks: np.ndarray) -> float:
        """
        Compute face tilt angle for normalization.
        
        Args:
            face_landmarks: Full face landmarks (optional)
            left_eye_landmarks: Left eye landmarks
            right_eye_landmarks: Right eye landmarks
            
        Returns:
            Face tilt angle in degrees
        """
        try:
            if face_landmarks is not None and len(face_landmarks) > 50:
                # Use MediaPipe face landmarks if available
                return GeometryUtils.compute_face_tilt(face_landmarks)
            else:
                # Fallback: use eye centers
                left_center = GeometryUtils.compute_centroid(left_eye_landmarks)
                right_center = GeometryUtils.compute_centroid(right_eye_landmarks)
                
                return GeometryUtils.compute_angle(left_center, right_center)
                
        except Exception as e:
            self.logger.debug(f"Face tilt computation failed: {e}")
            return 0.0  # Assume no tilt
    
    def _combine_eye_directions(self, left_analysis: Dict[str, float], right_analysis: Dict[str, float]) -> Dict[str, float]:
        """
        Combine direction analysis from both eyes.
        
        Args:
            left_analysis: Left eye direction measurements
            right_analysis: Right eye direction measurements
            
        Returns:
            Combined analysis dictionary
        """
        combined = {}
        
        try:
            # Average the main angle measurements
            left_angle = left_analysis.get("mean_robust_angle", left_analysis.get("normalized_angle", 0.0))
            right_angle = right_analysis.get("mean_robust_angle", right_analysis.get("normalized_angle", 0.0))
            
            combined["average_angle"] = (left_angle + right_angle) / 2
            combined["angle_difference"] = abs(left_angle - right_angle)
            
            # Symmetry analysis
            combined["symmetry_score"] = max(0, 1 - combined["angle_difference"] / 30.0)  # Normalize by 30 degrees
            
            # Weighted average (give more weight to more symmetric measurements)
            symmetry_weight = combined["symmetry_score"]
            if symmetry_weight > 0.5:
                combined["weighted_angle"] = combined["average_angle"]
            else:
                # If asymmetric, use the less extreme angle
                if abs(left_angle) < abs(right_angle):
                    combined["weighted_angle"] = left_angle
                else:
                    combined["weighted_angle"] = right_angle
            
            # Confidence based on consistency
            angle_consistency = 1 - min(1.0, combined["angle_difference"] / 20.0)
            combined["measurement_confidence"] = angle_consistency
            
        except Exception as e:
            self.logger.warning(f"Eye direction combination failed: {e}")
            combined = {
                "average_angle": 0.0,
                "weighted_angle": 0.0,
                "symmetry_score": 0.5,
                "measurement_confidence": 0.5
            }
            
        return combined
    
    def _classify_from_angles(self, combined_analysis: Dict[str, float]) -> Dict[str, any]:
        """
        Make final classification decision based on angle measurements.
        
        Args:            combined_analysis: Combined angle analysis
            
        Returns:
            Classification result with confidence
        """
        try:
            # Use weighted angle for decision
            angle = combined_analysis.get("weighted_angle", 0.0)
            measurement_confidence = combined_analysis.get("measurement_confidence", 0.5)
            
            # Classification logic
            if angle >= self._thresholds['upturn_angle_min']:
                direction = "upturn"
                # Confidence increases with angle magnitude
                angle_confidence = min(1.0, abs(angle) / 15.0)
            elif angle <= self._thresholds['downturn_angle_max']:
                direction = "downturn"
                angle_confidence = min(1.0, abs(angle) / 15.0)
            else:
                direction = "neutral"
                # Confidence is higher for angles closer to zero
                neutral_tolerance = self._thresholds.get('neutral_tolerance', 2.0)
                angle_confidence = max(0.3, 1.0 - abs(angle) / (neutral_tolerance * 5.0))
            
            # Combined confidence
            final_confidence = (angle_confidence + measurement_confidence) / 2
            
            return {
                "direction": direction,
                "confidence": final_confidence,
                "decision_angle": angle,
                "angle_confidence": angle_confidence,
                "measurement_confidence": measurement_confidence
            }
            
        except Exception as e:
            self.logger.error(f"Direction classification failed: {e}")
            return {
                "direction": "unknown",
                "confidence": 0.0,
                "decision_angle": 0.0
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
            if not GeometryUtils.validate_landmarks(eye_landmarks, required_points=3):
                return False
                
            if eye_landmarks.shape[1] < 2:
                return False
                
        return True
