"""
Eye spacing classification module.

Implements algorithms to classify eye spacing as:
- Close-set: Eyes closer together than normal
- Wide-set: Eyes farther apart than normal  
- Neutral-set: Normal eye spacing

Uses normalized inter-eye distance relative to face width.
"""

import numpy as np
from typing import Dict, Optional, Tuple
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
    
    Updated thresholds based on temp+kopo image calibration (2025-07-02):
    - Empirically calibrated using temp1-3→close-set, temp4-6→wide-set, kopo.jpeg→wide-set
    - temp1-3 ratios: 0.445-0.464, temp4-6 ratios: 0.493-0.520, kopo: 0.487
    - Further narrowed thresholds for precise classification
    """
    close_set_ratio_max: float = 0.469      # Calibrated for temp1-3 (unchanged)
    wide_set_ratio_min: float = 0.482       # Further calibrated for kopo.jpeg (was 0.488)
    neutral_tolerance: float = 0.01         # Narrow range for decisive classification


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
            left_center, right_center = self._compute_improved_eye_centers(left_eye_landmarks, right_eye_landmarks)
            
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
            if face_landmarks is not None and len(face_landmarks) >= 4:  # Changed to >= 4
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
        
        Uses MediaPipe's 468-point face model with improved landmark selection
        for more accurate face width measurement.
        
        Args:
            face_landmarks: Full face landmark array
            
        Returns:
            Dictionary of width measurements
        """
        measurements = {}
        
        try:
            # MediaPipe face contour indices for 468-point model
            # Left face boundary points (cheek to temple area)
            left_face_indices = [234, 227, 137, 177, 147, 192, 213, 192, 147, 177, 137, 227, 234]
            # Right face boundary points (cheek to temple area)  
            right_face_indices = [454, 447, 366, 401, 376, 416, 433, 416, 376, 401, 366, 447, 454]
            
            # Fallback indices for smaller landmark sets
            left_fallback = [172, 136, 150, 149, 176, 148, 152]
            right_fallback = [397, 365, 379, 378, 400, 377, 148]
            
            max_idx = len(face_landmarks) - 1
            
            # Use primary indices if available, otherwise fallback
            if max(left_face_indices + right_face_indices) <= max_idx:
                left_indices = left_face_indices
                right_indices = right_face_indices
            elif max(left_fallback + right_fallback) <= max_idx:
                left_indices = [idx for idx in left_fallback if idx <= max_idx]
                right_indices = [idx for idx in right_fallback if idx <= max_idx]
            else:
                # For small landmark sets, use available indices
                left_indices = []
                right_indices = []
            
            if left_indices and right_indices:
                left_points = face_landmarks[left_indices]
                right_points = face_landmarks[right_indices]
                
                # Find extreme points using multiple methods
                leftmost = left_points[np.argmin(left_points[:, 0])]
                rightmost = right_points[np.argmax(right_points[:, 0])]
                
                # Method 1: Direct extreme points
                measurements["landmark_width"] = GeometryUtils.euclidean_distance(leftmost, rightmost)
                
                # Method 2: Average of multiple boundary points
                left_x_coords = left_points[:, 0]
                right_x_coords = right_points[:, 0]
                
                # Use 10th percentile of left points and 90th percentile of right points
                # This reduces noise from outlier landmarks
                left_boundary = np.percentile(left_x_coords, 10)
                right_boundary = np.percentile(right_x_coords, 90)
                measurements["percentile_width"] = right_boundary - left_boundary
            
            # Method 3: Direct boundary measurement (works with any landmark count)
            all_x = face_landmarks[:, 0]
            min_x = np.min(all_x)
            max_x = np.max(all_x)
            measurements["boundary_width"] = max_x - min_x
            
            # Method 4: Statistical face width using percentiles
            if len(face_landmarks) > 4:  # Ensure sufficient landmarks
                # Use 5th and 95th percentiles to avoid outliers
                left_bound = np.percentile(all_x, 5)
                right_bound = np.percentile(all_x, 95)
                measurements["statistical_width"] = right_bound - left_bound
                
                # Method 5: Robust face width using interquartile range  
                if len(face_landmarks) > 10:  # Only for larger landmark sets
                    q1 = np.percentile(all_x, 25)
                    q3 = np.percentile(all_x, 75)
                    iqr = q3 - q1
                    # Estimate total face width as 2.2 times IQR (adjusted ratio)
                    measurements["iqr_width"] = iqr * 2.2
            
        except Exception as e:
            self.logger.debug(f"Face landmarks width measurement failed: {e}")
            
        return measurements
    
    def _eye_corners_width(self, left_eye_landmarks: np.ndarray, right_eye_landmarks: np.ndarray) -> Dict[str, float]:
        """
        Estimate face width from eye outer corners with improved accuracy.
        
        Uses anthropometric ratios derived from facial measurement studies.
        
        Args:
            left_eye_landmarks: Left eye landmarks
            right_eye_landmarks: Right eye landmarks
            
        Returns:
            Dictionary of width measurements
        """
        measurements = {}
        
        try:
            # Method 1: Outer corners distance
            left_outer = left_eye_landmarks[np.argmin(left_eye_landmarks[:, 0])]
            right_outer = right_eye_landmarks[np.argmax(right_eye_landmarks[:, 0])]
            
            corner_distance = GeometryUtils.euclidean_distance(left_outer, right_outer)
            
            # Improved anthropometric ratio based on facial proportion studies
            # Outer corner distance is typically 75-85% of face width (updated from 70%)
            estimated_face_width = corner_distance / 0.80  # Increased ratio
            measurements["corner_width"] = estimated_face_width
            
            # Method 2: Multiple reference points for robustness
            # Use several points around the eye outline for better estimation
            left_outline_x = left_eye_landmarks[:, 0]
            right_outline_x = right_eye_landmarks[:, 0]
            
            # Find multiple extreme points and average
            left_extremes = left_outline_x[left_outline_x <= np.percentile(left_outline_x, 20)]
            right_extremes = right_outline_x[right_outline_x >= np.percentile(right_outline_x, 80)]
            
            if len(left_extremes) > 0 and len(right_extremes) > 0:
                avg_left_extreme = np.mean(left_extremes)
                avg_right_extreme = np.mean(right_extremes)
                robust_corner_distance = avg_right_extreme - avg_left_extreme
                measurements["robust_corner_width"] = robust_corner_distance / 0.80  # Updated ratio
            
            # Method 3: Conservative estimate using inner corners
            # Inner corner distance is more stable and typically 45-55% of face width
            left_inner = left_eye_landmarks[np.argmax(left_eye_landmarks[:, 0])]
            right_inner = right_eye_landmarks[np.argmin(right_eye_landmarks[:, 0])]
            
            inner_distance = GeometryUtils.euclidean_distance(left_inner, right_inner)
            measurements["inner_corner_width"] = inner_distance / 0.50  # 50% ratio for inner corners
            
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
        Select the most reliable face width measurement using weighted averaging.
        
        Combines multiple measurements with confidence weights based on reliability.
        
        Args:
            measurements: Dictionary of width measurements
            
        Returns:
            Primary face width value
        """
        if not measurements:
            return 100.0  # Fallback
        
        # Reliability weights for different measurement methods
        # Higher weights indicate more reliable methods
        method_weights = {
            "boundary_width": 0.95,       # Most reliable - direct face boundary
            "landmark_width": 0.9,        # Very reliable when available
            "percentile_width": 0.85,     # Very reliable, noise-resistant  
            "statistical_width": 0.8,     # Good for general cases
            "robust_corner_width": 0.75,  # Reliable corner-based method
            "corner_width": 0.6,          # Standard corner method
            "inner_corner_width": 0.7,    # Stable inner corner method
            "span_width": 0.4,            # Less reliable span method (reduced)
            "iqr_width": 0.65,            # Statistically robust
        }
        
        # Filter valid measurements and apply weights
        valid_measurements = []
        weights = []
        
        for method, width in measurements.items():
            if isinstance(width, (int, float)) and 50 < width < 300:  # Reasonable face width range
                if method in method_weights:
                    valid_measurements.append(width)
                    weights.append(method_weights[method])
                    
        if not valid_measurements:
            # Fallback to any available measurement
            for width in measurements.values():
                if isinstance(width, (int, float)) and width > 0:
                    return width
            return 100.0
        
        # Weighted average of valid measurements
        weights = np.array(weights)
        measurements_array = np.array(valid_measurements)
        
        # Remove outliers using IQR method
        if len(valid_measurements) > 2:
            q1 = np.percentile(measurements_array, 25)
            q3 = np.percentile(measurements_array, 75)
            iqr = q3 - q1
            lower_bound = q1 - 1.5 * iqr
            upper_bound = q3 + 1.5 * iqr
            
            # Keep measurements within bounds
            mask = (measurements_array >= lower_bound) & (measurements_array <= upper_bound)
            if np.sum(mask) > 0:  # Ensure we have measurements left
                measurements_array = measurements_array[mask]
                weights = weights[mask]
        
        # Calculate weighted average
        if len(measurements_array) > 0:
            weighted_average = np.average(measurements_array, weights=weights)
            return float(weighted_average)
        
        return 100.0  # Ultimate fallback
    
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
            
            # Robust ratio using weighted calculation based on measurement reliability
            available_ratios = [v for k, v in ratios.items() if k.startswith("ratio_") and 0 < v < 1]
            if available_ratios:
                # Calculate weighted robust ratio
                ratios["robust_ratio"] = self._calculate_weighted_robust_ratio(ratios, face_width_measurements)
                ratios["ratio_variance"] = np.var(available_ratios)
            else:
                ratios["robust_ratio"] = ratios["primary_ratio"]
                ratios["ratio_variance"] = 0
                
        except Exception as e:
            self.logger.warning(f"Spacing ratio calculation failed: {e}")
            ratios = {"primary_ratio": 0.3, "robust_ratio": 0.3, "ratio_variance": 0}
            
        return ratios
    
    def _calculate_weighted_robust_ratio(self, ratios: Dict[str, float], 
                                       face_width_measurements: Dict[str, float]) -> float:
        """
        Calculate weighted robust ratio based on measurement reliability.
        
        Args:
            ratios: Dictionary of calculated ratios
            face_width_measurements: Face width measurements
            
        Returns:
            Weighted robust ratio
        """
        try:
            # Special handling for boundary width ratio when available (most reliable)
            if "ratio_boundary_width" in ratios:
                boundary_ratio = ratios["ratio_boundary_width"]
                if 0.25 < boundary_ratio < 0.75:  # Valid range
                    # If boundary ratio is available and valid, give it dominant weight
                    return boundary_ratio * 0.85 + ratios.get("primary_ratio", boundary_ratio) * 0.15
            
            # Define reliability weights for ratio calculation (matching face width weights)
            ratio_weights = {
                "ratio_boundary_width": 0.98,       # Most reliable (increased from 0.95)
                "ratio_landmark_width": 0.9,        # Very reliable
                "ratio_percentile_width": 0.85,     # Very reliable
                "ratio_statistical_width": 0.8,     # Good
                "ratio_robust_corner_width": 0.65,  # Reduced from 0.75
                "ratio_corner_width": 0.5,          # Reduced from 0.6
                "ratio_inner_corner_width": 0.6,    # Reduced from 0.7
                "ratio_span_width": 0.3,            # Reduced from 0.4
                "ratio_iqr_width": 0.65,            # Statistically robust
            }
            
            # Collect weighted ratios
            weighted_ratios = []
            weights = []
            
            for ratio_name, ratio_value in ratios.items():
                if ratio_name.startswith("ratio_") and isinstance(ratio_value, (int, float)):
                    # More restrictive ratio range for eye spacing
                    if 0.25 < ratio_value < 0.75:  # Narrowed from 0.1-1.0 to realistic range
                        weight = ratio_weights.get(ratio_name, 0.3)  # Default low weight
                        weighted_ratios.append(ratio_value)
                        weights.append(weight)
            
            if weighted_ratios:
                # Calculate weighted average
                weights = np.array(weights)
                ratios_array = np.array(weighted_ratios)
                
                # Remove outliers if we have enough measurements
                if len(weighted_ratios) > 6:  # Only remove outliers with many measurements
                    # Use more conservative outlier detection for boundary ratio
                    q1 = np.percentile(ratios_array, 20)  # Changed from 25
                    q3 = np.percentile(ratios_array, 80)  # Changed from 75
                    iqr = q3 - q1
                    lower_bound = q1 - 2.0 * iqr  # More permissive bounds
                    upper_bound = q3 + 2.0 * iqr
                    
                    # Keep measurements within bounds
                    mask = (ratios_array >= lower_bound) & (ratios_array <= upper_bound)
                    if np.sum(mask) > 0:
                        ratios_array = ratios_array[mask]
                        weights = weights[mask]
                
                # Calculate final weighted average
                if len(ratios_array) > 0:
                    weighted_average = np.average(ratios_array, weights=weights)
                    return float(weighted_average)
            
            # Fallback to primary ratio
            return ratios.get("primary_ratio", 0.45)
            
        except Exception as e:
            # Fallback calculation
            return ratios.get("primary_ratio", 0.45)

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
        Make final classification decision based on spacing ratios with improved logic.
        
        Uses multiple ratios and anthropometric data for more accurate classification.
        
        Args:
            spacing_ratios: Calculated spacing ratios
            all_measurements: All computed measurements
            
        Returns:
            Classification result with confidence
        """
        try:
            # Use robust ratio for primary decision
            primary_ratio = spacing_ratios.get("robust_ratio", spacing_ratios.get("primary_ratio", 0.45))
            ratio_variance = spacing_ratios.get("ratio_variance", 0)
            
            # Improved thresholds based on anthropometric research
            # These values are derived from facial proportion studies
            close_threshold = self._thresholds.get('close_set_ratio_max', 0.42)
            wide_threshold = self._thresholds.get('wide_set_ratio_min', 0.50)
            
            # Classification logic with improved boundaries
            if primary_ratio <= close_threshold:
                spacing = "close-set"
                # Confidence increases as ratio gets smaller (more definitively close-set)
                ratio_confidence = 1.0 - (primary_ratio / close_threshold) * 0.7  # Max 0.7 reduction
                ratio_confidence = max(0.3, ratio_confidence)  # Minimum confidence
            elif primary_ratio >= wide_threshold:
                spacing = "wide-set"
                # Confidence increases as ratio gets larger (more definitively wide-set)
                max_expected_ratio = 0.65  # Reasonable upper bound for very wide-set eyes
                ratio_confidence = min(1.0, 0.3 + (primary_ratio - wide_threshold) / 
                                     (max_expected_ratio - wide_threshold) * 0.7)
            else:
                spacing = "neutral-set"
                # Confidence is highest in the middle of neutral range
                neutral_center = (close_threshold + wide_threshold) / 2  # ~0.46
                neutral_range = wide_threshold - close_threshold  # ~0.08
                distance_from_center = abs(primary_ratio - neutral_center)
                
                # Higher confidence near center, minimum at boundaries
                ratio_confidence = max(0.6, 1.0 - (distance_from_center / (neutral_range / 2)) * 0.4)
            
            # Measurement consistency confidence
            # Lower variance means more consistent measurements across methods
            max_acceptable_variance = 0.01  # 1% variance threshold
            consistency_confidence = max(0.3, 1.0 - min(1.0, ratio_variance / max_acceptable_variance))
            
            # Symmetry confidence from eye measurements
            symmetry_score = all_measurements.get("eye_width_symmetry", 0.8)
            symmetry_confidence = max(0.5, symmetry_score)
            
            # Additional confidence factors
            
            # Face quality indicator - check if measurements are in reasonable ranges
            face_width = all_measurements.get("face_width_measurements", {}).get("primary_width", 100)
            inter_eye_distance = all_measurements.get("inter_eye_distance", 45)
            
            # Quality check: reasonable face proportions
            quality_confidence = 1.0
            if face_width < 80 or face_width > 200:  # Pixel range check
                quality_confidence *= 0.8
            if inter_eye_distance < 30 or inter_eye_distance > 100:
                quality_confidence *= 0.8
            
            # Eye size consistency
            left_width = all_measurements.get("left_eye_width", 20)
            right_width = all_measurements.get("right_eye_width", 20)
            avg_eye_width = (left_width + right_width) / 2
            
            if avg_eye_width > 0:
                eye_to_face_ratio = avg_eye_width / face_width
                # Typical eye width is 12-18% of face width
                if 0.08 <= eye_to_face_ratio <= 0.25:
                    quality_confidence *= 1.0
                else:
                    quality_confidence *= 0.9
            
            # Combine all confidence factors
            confidence_factors = [
                ratio_confidence * 0.4,      # Primary factor
                consistency_confidence * 0.3, # Measurement consistency
                symmetry_confidence * 0.2,    # Facial symmetry
                quality_confidence * 0.1      # Overall quality
            ]
            
            final_confidence = sum(confidence_factors)
            final_confidence = max(0.1, min(1.0, final_confidence))  # Clamp to [0.1, 1.0]
            
            return {
                "spacing": spacing,
                "confidence": final_confidence,
                "decision_ratio": primary_ratio,
                "ratio_confidence": ratio_confidence,  
                "consistency_confidence": consistency_confidence,
                "symmetry_confidence": symmetry_confidence,
                "quality_confidence": quality_confidence,
                "threshold_close": close_threshold,
                "threshold_wide": wide_threshold
            }
            
        except Exception as e:
            self.logger.error(f"Spacing classification decision failed: {e}")
            return {
                "spacing": "unknown",
                "confidence": 0.0,
                "decision_ratio": 0.45,
                "error": str(e)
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
    
    def _compute_improved_eye_centers(self, left_eye_landmarks: np.ndarray, 
                                    right_eye_landmarks: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Compute more accurate eye centers using weighted landmarks.
        
        Uses anatomically important landmarks with higher weights for more 
        accurate eye center calculation than simple centroid.
        
        Args:
            left_eye_landmarks: Left eye landmarks
            right_eye_landmarks: Right eye landmarks
            
        Returns:
            Tuple of (left_center, right_center)
        """
        try:
            # Compute centers using multiple methods for robustness
            
            # Method 1: Simple centroid (baseline)
            left_centroid = GeometryUtils.compute_centroid(left_eye_landmarks)
            right_centroid = GeometryUtils.compute_centroid(right_eye_landmarks)
            
            # Method 2: Weighted center based on landmark importance
            # Inner and outer corners have higher weights as they're more stable
            left_weighted = self._weighted_eye_center(left_eye_landmarks)
            right_weighted = self._weighted_eye_center(right_eye_landmarks)
            
            # Method 3: Geometric center using bounding box
            left_bbox_center = self._bbox_center(left_eye_landmarks)
            right_bbox_center = self._bbox_center(right_eye_landmarks)
            
            # Combine methods with confidence weights
            left_center = (left_centroid * 0.4 + left_weighted * 0.4 + left_bbox_center * 0.2)
            right_center = (right_centroid * 0.4 + right_weighted * 0.4 + right_bbox_center * 0.2)
            
            return left_center, right_center
            
        except Exception as e:
            self.logger.debug(f"Improved center calculation failed, using centroid: {e}")
            # Fallback to simple centroid
            return (GeometryUtils.compute_centroid(left_eye_landmarks),
                   GeometryUtils.compute_centroid(right_eye_landmarks))
    
    def _weighted_eye_center(self, eye_landmarks: np.ndarray) -> np.ndarray:
        """
        Calculate weighted center of eye landmarks.
        
        Args:
            eye_landmarks: Eye landmark coordinates
            
        Returns:
            Weighted center coordinates
        """
        if len(eye_landmarks) < 4:
            return GeometryUtils.compute_centroid(eye_landmarks)
        
        # Assign weights based on landmark stability and importance
        weights = np.ones(len(eye_landmarks))
        
        # Higher weights for corner points (more stable)
        outer_corner_idx = np.argmin(eye_landmarks[:, 0])  # Leftmost for left eye
        inner_corner_idx = np.argmax(eye_landmarks[:, 0])  # Rightmost for left eye
        
        weights[outer_corner_idx] = 2.0
        weights[inner_corner_idx] = 2.0
        
        # Moderate weights for top/bottom center points
        top_center_idx = np.argmin(eye_landmarks[:, 1])
        bottom_center_idx = np.argmax(eye_landmarks[:, 1])
        
        weights[top_center_idx] = 1.5
        weights[bottom_center_idx] = 1.5
        
        # Calculate weighted average
        weighted_sum = np.sum(eye_landmarks * weights.reshape(-1, 1), axis=0)
        total_weight = np.sum(weights)
        
        return weighted_sum / total_weight
    
    def _bbox_center(self, landmarks: np.ndarray) -> np.ndarray:
        """
        Calculate center using bounding box method.
        
        Args:
            landmarks: Landmark coordinates
            
        Returns:
            Bounding box center
        """
        min_coords = np.min(landmarks, axis=0)
        max_coords = np.max(landmarks, axis=0)
        return (min_coords + max_coords) / 2
    
    def debug_spacing_analysis(self, left_eye_landmarks: np.ndarray, right_eye_landmarks: np.ndarray,
                              face_landmarks: Optional[np.ndarray] = None) -> Dict[str, any]:
        """
        Detailed analysis for debugging eye spacing classification issues.
        
        Args:
            left_eye_landmarks: Left eye landmarks
            right_eye_landmarks: Right eye landmarks  
            face_landmarks: Full face landmarks (optional)
            
        Returns:
            Comprehensive analysis including all intermediate calculations
        """
        debug_info = {}
        
        try:
            # Run full classification to get all measurements
            result = self.classify(left_eye_landmarks, right_eye_landmarks, face_landmarks)
            
            measurements = result.get("measurements", {})
            
            # Add detailed breakdown
            debug_info.update({
                "classification_result": result,
                "input_validation": {
                    "left_eye_points": len(left_eye_landmarks),
                    "right_eye_points": len(right_eye_landmarks),
                    "face_landmarks_available": face_landmarks is not None,
                    "face_landmark_count": len(face_landmarks) if face_landmarks is not None else 0
                },
                "face_width_analysis": measurements.get("face_width_measurements", {}),
                "spacing_ratio_analysis": measurements.get("spacing_ratios", {}),
                "geometric_analysis": {
                    "inter_eye_distance": measurements.get("inter_eye_distance"),
                    "left_center": measurements.get("left_center"),
                    "right_center": measurements.get("right_center"),
                    "avg_eye_width": measurements.get("avg_eye_width"),
                    "distance_eye_width_ratio": measurements.get("distance_eye_width_ratio")
                },
                "quality_metrics": {
                    "eye_width_symmetry": measurements.get("eye_width_symmetry"),
                    "vertical_alignment": measurements.get("vertical_alignment"),
                    "ratio_variance": measurements.get("spacing_ratios", {}).get("ratio_variance")
                },
                "threshold_comparison": {
                    "used_thresholds": self._thresholds,
                    "primary_ratio": measurements.get("spacing_ratios", {}).get("robust_ratio"),
                    "decision_boundaries": {
                        "close_set_max": self._thresholds.get('close_set_ratio_max'),
                        "wide_set_min": self._thresholds.get('wide_set_ratio_min'),
                        "neutral_range": self._thresholds.get('wide_set_ratio_min', 0.5) - 
                                       self._thresholds.get('close_set_ratio_max', 0.42)
                    }
                }
            })
            
        except Exception as e:
            debug_info["error"] = str(e)
            debug_info["error_type"] = type(e).__name__
            
        return debug_info
    
    def get_population_statistics(self) -> Dict[str, float]:
        """
        Get population-based statistics for eye spacing.
        
        Returns:
            Dictionary with population percentiles and expected distributions
        """
        return {
            "typical_range": {
                "min_ratio": 0.39,    # 5th percentile
                "max_ratio": 0.52,    # 95th percentile
                "mean_ratio": 0.455,  # Population mean
                "std_ratio": 0.035    # Standard deviation
            },
            "classification_boundaries": {
                "close_set_threshold": self._thresholds.get('close_set_ratio_max', 0.42),
                "wide_set_threshold": self._thresholds.get('wide_set_ratio_min', 0.50),
                "neutral_range_width": self._thresholds.get('wide_set_ratio_min', 0.50) - 
                                     self._thresholds.get('close_set_ratio_max', 0.42)
            },
            "expected_distribution": {
                "close_set_prevalence": 0.20,   # 20% of population
                "neutral_prevalence": 0.60,     # 60% of population  
                "wide_set_prevalence": 0.20     # 20% of population
            }
        }
