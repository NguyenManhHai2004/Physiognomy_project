"""
Eye spacing classification module.

Implements algorithms to classify eye spacing as:
- Close-set: Eyes closer together than normal
- Wide-set: Eyes farther apart than normal  
- Neutral-set: Normal eye spacing

Uses normalized inter-eye distance relative to face width.
"""

import numpy as np
from typing import Dict, Optional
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
class EyeSpacingThresholds:
    """
    DEPRECATED: Legacy threshold configuration for eye spacing classification.
    
    Use ThresholdManager for dynamic, environment-based configuration.
    This class is kept for backward compatibility.
    """
    close_set_ratio_max: float = 0.28      # Max ratio for close-set
    wide_set_ratio_min: float = 0.35       # Min ratio for wide-set
    neutral_tolerance: float = 0.02        # Tolerance around neutral range


class EyeSpacingClassifier:
    """
    Classifies eye spacing based on normalized inter-eye distance.
    
    Algorithm:
    1. Compute eye centers from landmarks
    2. Calculate inter-eye distance
    3. Measure face width from landmarks
    4. Normalize: ratio = inter_eye_distance / face_width
    5. Classify based on population-derived thresholds
    
    Now uses ThresholdManager for dynamic, environment-based configuration.
    """
    
    def __init__(self, 
                 thresholds: Optional[EyeSpacingThresholds] = None,
                 threshold_manager: Optional[ThresholdManager] = None):
        """
        Initialize eye spacing classifier.
        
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
            self.logger.warning("Using deprecated EyeSpacingThresholds. Consider using ThresholdManager.")
            self.threshold_manager = ThresholdManager()
            # Override with legacy values
            legacy_config = {
                'close_set_ratio_max': thresholds.close_set_ratio_max,
                'wide_set_ratio_min': thresholds.wide_set_ratio_min,
                'neutral_tolerance': thresholds.neutral_tolerance
            }
            for key, value in legacy_config.items():
                self.threshold_manager.update_threshold(f'eye_spacing.{key}', value)
        else:
            # Default: use current environment configuration
            self.threshold_manager = ThresholdManager()
        
        # Cache current thresholds for performance
        self._update_threshold_cache()
        
    def _update_threshold_cache(self):
        """Update cached thresholds from ThresholdManager."""
        self._thresholds = self.threshold_manager.get_eye_spacing_thresholds()
        
    def reload_config(self):
        """Reload configuration from ThresholdManager."""
        self.threshold_manager.reload()
        self._update_threshold_cache()
        self.logger.info("Eye spacing classifier configuration reloaded")
        
    def classify(self, left_eye_landmarks: np.ndarray, right_eye_landmarks: np.ndarray,
                face_landmarks: Optional[np.ndarray] = None) -> Dict[str, any]:
        """
        Classify eye spacing between both eyes.
        
        Args:
            left_eye_landmarks: Left eye landmark coordinates (N, 2)
            right_eye_landmarks: Right eye landmark coordinates (N, 2)
            face_landmarks: Full face landmarks for face width measurement
            
        Returns:
            Dictionary containing:
            - eye_spacing: "close-set", "wide-set", or "neutral-set"
            - confidence: Classification confidence score
            - measurements: Detailed spacing measurements
            
        Raises:
            ValueError: If landmarks are invalid
        """
        try:
            # Validate inputs
            if not self._validate_landmarks(left_eye_landmarks, right_eye_landmarks):
                raise ValueError("Invalid eye landmarks provided")
            
            # Compute eye centers
            left_center = GeometryUtils.compute_centroid(left_eye_landmarks)
            right_center = GeometryUtils.compute_centroid(right_eye_landmarks)
            
            # Calculate inter-eye distance
            inter_eye_distance = GeometryUtils.euclidean_distance(left_center, right_center)
            
            # Measure face width using multiple methods
            face_width_measurements = self._measure_face_width(
                face_landmarks, left_eye_landmarks, right_eye_landmarks
            )
            
            # Calculate spacing ratios
            spacing_ratios = self._calculate_spacing_ratios(
                inter_eye_distance, face_width_measurements
            )
            
            # Additional measurements for robustness
            additional_measurements = self._compute_additional_measurements(
                left_eye_landmarks, right_eye_landmarks, left_center, right_center
            )
            
            # Combine all measurements
            all_measurements = {
                "inter_eye_distance": inter_eye_distance,
                "left_center": left_center.tolist(),
                "right_center": right_center.tolist(),
                "face_width_measurements": face_width_measurements,
                "spacing_ratios": spacing_ratios,
                **additional_measurements
            }
            
            # Make classification decision
            classification = self._classify_from_ratios(spacing_ratios, all_measurements)
            
            return {
                "eye_spacing": classification["spacing"],
                "confidence": classification["confidence"],
                "measurements": all_measurements
            }
            
        except Exception as e:
            self.logger.error(f"Eye spacing classification failed: {e}")
            return {
                "eye_spacing": "unknown",
                "confidence": 0.0,
                "measurements": {}
            }
    
    def _measure_face_width(self, face_landmarks: Optional[np.ndarray],
                           left_eye_landmarks: np.ndarray, right_eye_landmarks: np.ndarray) -> Dict[str, float]:
        """
        Measure face width using multiple methods for robustness.
        
        Args:
            face_landmarks: Full face landmarks (optional)
            left_eye_landmarks: Left eye landmarks
            right_eye_landmarks: Right eye landmarks
            
        Returns:
            Dictionary of face width measurements
        """
        measurements = {}
        
        try:
            # Method 1: Use face landmarks if available
            if face_landmarks is not None and len(face_landmarks) > 50:
                measurements.update(self._face_landmarks_width(face_landmarks))
            
            # Method 2: Estimate from eye outer corners
            measurements.update(self._eye_corners_width(left_eye_landmarks, right_eye_landmarks))
            
            # Method 3: Use eye span method
            measurements.update(self._eye_span_width(left_eye_landmarks, right_eye_landmarks))
            
            # Select most reliable measurement
            measurements["primary_width"] = self._select_primary_width(measurements)
            
        except Exception as e:
            self.logger.warning(f"Face width measurement failed: {e}")
            # Fallback: estimate from eye positions
            left_center = GeometryUtils.compute_centroid(left_eye_landmarks)
            right_center = GeometryUtils.compute_centroid(right_eye_landmarks)
            fallback_width = GeometryUtils.euclidean_distance(left_center, right_center) * 2.5
            measurements = {"primary_width": fallback_width, "fallback_used": True}
            
        return measurements
    
    def _face_landmarks_width(self, face_landmarks: np.ndarray) -> Dict[str, float]:
        """
        Measure face width using full face landmarks.
        
        Args:
            face_landmarks: Full face landmark array
            
        Returns:
            Dictionary of width measurements
        """
        measurements = {}
        
        try:
            # MediaPipe face contour indices (approximate)
            # These indices work for MediaPipe's 468-point face model
            left_face_indices = [172, 136, 150, 149, 176, 148, 152, 377]  # Left face contour
            right_face_indices = [397, 365, 379, 378, 400, 377, 152, 148]  # Right face contour
            
            # Find available indices within landmarks range
            max_idx = len(face_landmarks) - 1
            
            left_valid = [idx for idx in left_face_indices if idx <= max_idx]
            right_valid = [idx for idx in right_face_indices if idx <= max_idx]
            
            if left_valid and right_valid:
                left_points = face_landmarks[left_valid]
                right_points = face_landmarks[right_valid]
                
                # Find extreme points
                leftmost = left_points[np.argmin(left_points[:, 0])]
                rightmost = right_points[np.argmax(right_points[:, 0])]
                
                measurements["landmark_width"] = GeometryUtils.euclidean_distance(leftmost, rightmost)
            
            # Alternative: use all landmarks to find face boundaries
            all_x = face_landmarks[:, 0]
            face_width_all = np.max(all_x) - np.min(all_x)
            measurements["boundary_width"] = face_width_all
            
        except Exception as e:
            self.logger.debug(f"Face landmarks width measurement failed: {e}")
            
        return measurements
    
    def _eye_corners_width(self, left_eye_landmarks: np.ndarray, right_eye_landmarks: np.ndarray) -> Dict[str, float]:
        """
        Estimate face width from eye outer corners.
        
        Args:
            left_eye_landmarks: Left eye landmarks
            right_eye_landmarks: Right eye landmarks
            
        Returns:
            Dictionary of width measurements
        """
        measurements = {}
        
        try:
            # Find outer corners (extreme points)
            left_outer = left_eye_landmarks[np.argmin(left_eye_landmarks[:, 0])]
            right_outer = right_eye_landmarks[np.argmax(right_eye_landmarks[:, 0])]
            
            corner_distance = GeometryUtils.euclidean_distance(left_outer, right_outer)
            
            # Estimate face width (outer corners are typically ~70% of face width)
            estimated_face_width = corner_distance / 0.7
            measurements["corner_width"] = estimated_face_width
            
        except Exception as e:
            self.logger.debug(f"Eye corners width measurement failed: {e}")
            
        return measurements
    
    def _eye_span_width(self, left_eye_landmarks: np.ndarray, right_eye_landmarks: np.ndarray) -> Dict[str, float]:
        """
        Estimate face width using eye span method.
        
        Args:
            left_eye_landmarks: Left eye landmarks
            right_eye_landmarks: Right eye landmarks
            
        Returns:
            Dictionary of width measurements
        """
        measurements = {}
        
        try:
            # Calculate individual eye widths
            left_width = np.max(left_eye_landmarks[:, 0]) - np.min(left_eye_landmarks[:, 0])
            right_width = np.max(right_eye_landmarks[:, 0]) - np.min(right_eye_landmarks[:, 0])
            avg_eye_width = (left_width + right_width) / 2
            
            # Calculate total span from leftmost to rightmost eye points
            leftmost = np.min(left_eye_landmarks[:, 0])
            rightmost = np.max(right_eye_landmarks[:, 0])
            total_span = rightmost - leftmost
            
            # Estimate face width (eye span is typically ~50% of face width)
            estimated_face_width = total_span / 0.5
            measurements["span_width"] = estimated_face_width
            measurements["eye_span"] = total_span
            measurements["avg_eye_width"] = avg_eye_width
            
        except Exception as e:
            self.logger.debug(f"Eye span width measurement failed: {e}")
            
        return measurements
    
    def _select_primary_width(self, measurements: Dict[str, float]) -> float:
        """
        Select the most reliable face width measurement.
        
        Args:
            measurements: Dictionary of width measurements
            
        Returns:
            Primary face width value
        """
        # Priority order for width measurements
        priority_order = ["landmark_width", "corner_width", "span_width", "boundary_width"]
        
        for method in priority_order:
            if method in measurements and measurements[method] > 0:
                return measurements[method]
        
        # Fallback to any available measurement
        for key, value in measurements.items():
            if isinstance(value, (int, float)) and value > 0:
                return value
                
        # Ultimate fallback
        return 100.0  # Default face width in pixels
    
    def _calculate_spacing_ratios(self, inter_eye_distance: float, face_width_measurements: Dict[str, float]) -> Dict[str, float]:
        """
        Calculate various spacing ratios for classification.
        
        Args:
            inter_eye_distance: Distance between eye centers
            face_width_measurements: Face width measurements
            
        Returns:
            Dictionary of spacing ratios
        """
        ratios = {}
        
        try:
            primary_width = face_width_measurements.get("primary_width", 100.0)
            
            # Primary ratio
            ratios["primary_ratio"] = inter_eye_distance / primary_width if primary_width > 0 else 0
            
            # Calculate ratios for all available width measurements
            for width_type, width_value in face_width_measurements.items():
                if isinstance(width_value, (int, float)) and width_value > 0:
                    ratio_key = f"ratio_{width_type}"
                    ratios[ratio_key] = inter_eye_distance / width_value
            
            # Robust ratio (median of available ratios)
            available_ratios = [v for k, v in ratios.items() if k.startswith("ratio_") and 0 < v < 1]
            if available_ratios:
                ratios["robust_ratio"] = np.median(available_ratios)
                ratios["ratio_variance"] = np.var(available_ratios)
            else:
                ratios["robust_ratio"] = ratios["primary_ratio"]
                ratios["ratio_variance"] = 0
                
        except Exception as e:
            self.logger.warning(f"Spacing ratio calculation failed: {e}")
            ratios = {"primary_ratio": 0.3, "robust_ratio": 0.3, "ratio_variance": 0}
            
        return ratios
    
    def _compute_additional_measurements(self, left_eye_landmarks: np.ndarray, right_eye_landmarks: np.ndarray,
                                       left_center: np.ndarray, right_center: np.ndarray) -> Dict[str, float]:
        """
        Compute additional measurements for robustness.
        
        Args:
            left_eye_landmarks: Left eye landmarks
            right_eye_landmarks: Right eye landmarks
            left_center: Left eye center
            right_center: Right eye center
            
        Returns:
            Dictionary of additional measurements
        """
        measurements = {}
        
        try:
            # Eye size measurements
            left_width = np.max(left_eye_landmarks[:, 0]) - np.min(left_eye_landmarks[:, 0])
            right_width = np.max(right_eye_landmarks[:, 0]) - np.min(right_eye_landmarks[:, 0])
            avg_eye_width = (left_width + right_width) / 2
            
            measurements["avg_eye_width"] = avg_eye_width
            measurements["left_eye_width"] = left_width
            measurements["right_eye_width"] = right_width
            
            # Inter-eye distance as multiple of eye width
            if avg_eye_width > 0:
                measurements["distance_eye_width_ratio"] = GeometryUtils.euclidean_distance(left_center, right_center) / avg_eye_width
            
            # Symmetry analysis
            eye_width_difference = abs(left_width - right_width)
            measurements["eye_width_symmetry"] = 1 - min(1.0, eye_width_difference / max(left_width, right_width))
            
            # Vertical alignment
            vertical_offset = abs(left_center[1] - right_center[1])
            measurements["vertical_alignment"] = vertical_offset
            
        except Exception as e:
            self.logger.debug(f"Additional measurements computation failed: {e}")
            
        return measurements
    
    def _classify_from_ratios(self, spacing_ratios: Dict[str, float], all_measurements: Dict[str, any]) -> Dict[str, any]:
        """
        Make final classification decision based on spacing ratios.
        
        Args:
            spacing_ratios: Calculated spacing ratios
            all_measurements: All computed measurements
            
        Returns:            Classification result with confidence
        """
        try:
            # Use robust ratio for primary decision
            primary_ratio = spacing_ratios.get("robust_ratio", spacing_ratios.get("primary_ratio", 0.3))
            ratio_variance = spacing_ratios.get("ratio_variance", 0)
            
            # Classification logic
            if primary_ratio <= self._thresholds['close_set_ratio_max']:
                spacing = "close-set"
                # Confidence increases as ratio gets smaller
                ratio_confidence = 1.0 - (primary_ratio / self._thresholds['close_set_ratio_max'])
            elif primary_ratio >= self._thresholds['wide_set_ratio_min']:
                spacing = "wide-set"
                # Confidence increases as ratio gets larger
                max_expected_ratio = 0.5  # Reasonable upper bound
                ratio_confidence = min(1.0, (primary_ratio - self._thresholds['wide_set_ratio_min']) / 
                                     (max_expected_ratio - self._thresholds['wide_set_ratio_min']))
            else:
                spacing = "neutral-set"
                # Confidence is highest in the middle of neutral range
                neutral_center = (self._thresholds['close_set_ratio_max'] + self._thresholds['wide_set_ratio_min']) / 2
                neutral_range = self._thresholds['wide_set_ratio_min'] - self._thresholds['close_set_ratio_max']
                distance_from_center = abs(primary_ratio - neutral_center)
                ratio_confidence = max(0.5, 1.0 - (distance_from_center / (neutral_range / 2)))
            
            # Measurement consistency confidence
            consistency_confidence = max(0.3, 1.0 - min(1.0, ratio_variance * 10))
            
            # Symmetry confidence
            symmetry_score = all_measurements.get("eye_width_symmetry", 0.8)
            
            # Combined confidence
            final_confidence = (ratio_confidence + consistency_confidence + symmetry_score) / 3
            
            return {
                "spacing": spacing,
                "confidence": final_confidence,
                "decision_ratio": primary_ratio,
                "ratio_confidence": ratio_confidence,
                "consistency_confidence": consistency_confidence,
                "symmetry_confidence": symmetry_score
            }
            
        except Exception as e:
            self.logger.error(f"Spacing classification decision failed: {e}")
            return {
                "spacing": "unknown",
                "confidence": 0.0,
                "decision_ratio": 0.3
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
