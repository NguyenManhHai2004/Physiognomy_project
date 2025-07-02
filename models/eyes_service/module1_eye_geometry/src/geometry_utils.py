"""
Geometric utility functions for eye feature analysis.

This module provides mathematical helper functions for:
- Ellipse fitting and analysis
- Angle computations and normalizations  
- Coordinate transformations
- Face tilt corrections
"""

import numpy as np
from typing import Tuple, List, Optional, Dict
import cv2
from scipy import optimize
import math


class GeometryUtils:
    """Mathematical utilities for geometric eye analysis."""
    
    @staticmethod
    def fit_ellipse(points: np.ndarray) -> Tuple[float, float, float]:
        """
        Fit an ellipse to a set of 2D points using least squares.
        
        Args:
            points: Array of shape (N, 2) containing (x, y) coordinates
            
        Returns:
            Tuple of (major_axis, minor_axis, eccentricity)
            
        Raises:
            ValueError: If insufficient points or fitting fails
        """
        if len(points) < 5:
            raise ValueError("Need at least 5 points to fit ellipse")
            
        try:
            # Use OpenCV's fitEllipse for robustness
            ellipse = cv2.fitEllipse(points.astype(np.float32))
            (center_x, center_y), (width, height), angle = ellipse
            
            # Calculate major and minor axes
            major_axis = max(width, height) / 2
            minor_axis = min(width, height) / 2
            
            # Calculate eccentricity: e = sqrt(1 - (b/a)^2)
            if major_axis > 0:
                eccentricity = np.sqrt(1 - (minor_axis / major_axis) ** 2)
            else:
                eccentricity = 0.0
                
            return major_axis, minor_axis, eccentricity
            
        except Exception as e:
            raise ValueError(f"Ellipse fitting failed: {e}")
    
    @staticmethod
    def compute_angle(point1: np.ndarray, point2: np.ndarray) -> float:
        """
        Compute angle between two points using atan2.
        
        Args:
            point1: First point (x, y)
            point2: Second point (x, y)
            
        Returns:
            Angle in degrees (-180 to 180)
        """
        dx = point2[0] - point1[0]
        dy = point2[1] - point1[1]
        angle_rad = np.arctan2(dy, dx)
        return np.degrees(angle_rad)
    
    @staticmethod
    def normalize_angle(angle: float, reference_angle: float = 0.0) -> float:
        """
        Normalize angle relative to a reference angle.
        
        Args:
            angle: Input angle in degrees
            reference_angle: Reference angle for normalization
            
        Returns:
            Normalized angle in degrees
        """
        normalized = angle - reference_angle
        
        # Wrap to [-180, 180] range
        while normalized > 180:
            normalized -= 360
        while normalized <= -180:
            normalized += 360
            
        return normalized
    
    @staticmethod
    def euclidean_distance(point1: np.ndarray, point2: np.ndarray) -> float:
        """
        Calculate Euclidean distance between two points.
        
        Args:
            point1: First point (x, y)
            point2: Second point (x, y)
            
        Returns:
            Distance between points
        """
        return np.sqrt(np.sum((point1 - point2) ** 2))
    
    @staticmethod
    def compute_centroid(points: np.ndarray) -> np.ndarray:
        """
        Compute centroid (geometric center) of a set of points.
        
        Args:
            points: Array of shape (N, 2) containing (x, y) coordinates
            
        Returns:
            Centroid coordinates as (x, y)
        """
        return np.mean(points, axis=0)
    
    @staticmethod
    def rotate_points(points: np.ndarray, angle: float, center: Optional[np.ndarray] = None) -> np.ndarray:
        """
        Rotate points around a center by given angle.
        
        Args:
            points: Array of shape (N, 2) containing (x, y) coordinates
            angle: Rotation angle in degrees
            center: Rotation center. If None, uses origin (0, 0)
            
        Returns:
            Rotated points
        """
        if center is None:
            center = np.array([0.0, 0.0])
            
        # Convert angle to radians
        angle_rad = np.radians(angle)
        
        # Create rotation matrix
        cos_a = np.cos(angle_rad)
        sin_a = np.sin(angle_rad)
        rotation_matrix = np.array([[cos_a, -sin_a],
                                   [sin_a, cos_a]])
        
        # Translate to origin, rotate, translate back
        translated = points - center
        rotated = translated @ rotation_matrix.T
        return rotated + center
    
    @staticmethod
    def compute_face_tilt(landmarks: np.ndarray, left_eye_idx: int = 33, right_eye_idx: int = 263) -> float:
        """
        Compute face tilt angle from eye landmarks.
        
        Args:
            landmarks: MediaPipe face landmarks array
            left_eye_idx: Index of left eye reference point
            right_eye_idx: Index of right eye reference point
            
        Returns:
            Face tilt angle in degrees
        """
        if len(landmarks) <= max(left_eye_idx, right_eye_idx):
            raise ValueError("Insufficient landmarks for face tilt computation")
            
        left_eye = landmarks[left_eye_idx]
        right_eye = landmarks[right_eye_idx]
        
        return GeometryUtils.compute_angle(left_eye, right_eye)
    
    @staticmethod
    def extract_eye_landmarks(landmarks: np.ndarray, eye_type: str = "left") -> np.ndarray:
        """
        Extract eye-specific landmarks from MediaPipe face landmarks.
        
        Args:
            landmarks: MediaPipe face landmarks array
            eye_type: "left" or "right" eye
            
        Returns:
            Array of eye landmarks
            
        Raises:
            ValueError: If invalid eye_type specified
        """
        # MediaPipe eye landmark indices
        if eye_type == "left":
            # Left eye landmarks (from viewer's perspective)
            indices = [33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246]
        elif eye_type == "right":
            # Right eye landmarks
            indices = [362, 382, 381, 380, 374, 373, 390, 249, 263, 466, 388, 387, 386, 385, 384, 398]
        else:
            raise ValueError("eye_type must be 'left' or 'right'")
            
        if len(landmarks) <= max(indices):
            raise ValueError(f"Insufficient landmarks. Need at least {max(indices)+1}, got {len(landmarks)}")
            
        return landmarks[indices]
    
    @staticmethod
    def compute_aspect_ratio(points: np.ndarray) -> float:
        """
        Compute height-to-width aspect ratio of point cloud.
        
        Args:
            points: Array of shape (N, 2) containing (x, y) coordinates
            
        Returns:
            Aspect ratio (height/width)
        """
        min_x, max_x = np.min(points[:, 0]), np.max(points[:, 0])
        min_y, max_y = np.min(points[:, 1]), np.max(points[:, 1])
        
        width = max_x - min_x
        height = max_y - min_y
        
        if width == 0:
            return float('inf')
        
        return height / width
    
    @staticmethod
    def validate_landmarks(landmarks: np.ndarray, required_points: int = 468) -> bool:
        """
        Validate MediaPipe landmarks array.
        
        Args:
            landmarks: Landmarks array to validate
            required_points: Minimum required number of landmarks
            
        Returns:
            True if valid, False otherwise
        """
        if landmarks is None:
            return False
            
        if not isinstance(landmarks, np.ndarray):
            return False
            
        if landmarks.shape[0] < required_points:
            return False
            
        if landmarks.shape[1] != 2 and landmarks.shape[1] != 3:
            return False
            
        # Check for invalid coordinates (NaN, inf)
        if np.any(np.isnan(landmarks)) or np.any(np.isinf(landmarks)):
            return False
            
        return True
    
    @staticmethod
    def compute_curvature(points: np.ndarray, window_size: int = 3) -> np.ndarray:
        """
        Compute local curvature along a curve of points.
        
        Args:
            points: Array of shape (N, 2) containing ordered (x, y) coordinates
            window_size: Size of local window for curvature computation
            
        Returns:
            Array of curvature values at each point
        """
        if len(points) < window_size:
            return np.zeros(len(points))
            
        curvatures = []
        half_window = window_size // 2
        
        for i in range(len(points)):
            start_idx = max(0, i - half_window)
            end_idx = min(len(points), i + half_window + 1)
            local_points = points[start_idx:end_idx]
            
            if len(local_points) >= 3:
                # Fit parabola and compute curvature
                try:
                    x_coords = local_points[:, 0]
                    y_coords = local_points[:, 1]
                    
                    # Polynomial fitting: y = ax^2 + bx + c
                    coeffs = np.polyfit(x_coords - x_coords[0], y_coords, 2)
                    a = coeffs[0]
                    
                    # Curvature = 2*|a| / (1 + (2ax + b)^2)^(3/2)
                    # For simplicity, use 2*|a| as curvature measure
                    curvature = 2 * abs(a) if not np.isnan(a) else 0.0
                    curvatures.append(curvature)
                except:
                    curvatures.append(0.0)
            else:
                curvatures.append(0.0)
                
        return np.array(curvatures)
    
    @staticmethod
    def compute_eyebrow_slope(eyebrow_landmarks: np.ndarray, face_tilt: float = 0.0) -> float:
        """
        Compute eyebrow slope angle.
        
        Args:
            eyebrow_landmarks: Eyebrow landmark coordinates
            face_tilt: Face tilt angle for normalization
            
        Returns:
            Eyebrow slope angle in degrees
        """
        if len(eyebrow_landmarks) < 3:
            return 0.0
            
        try:
            # Fit line through eyebrow points
            x_coords = eyebrow_landmarks[:, 0]
            y_coords = eyebrow_landmarks[:, 1]
            
            # Linear regression
            coeffs = np.polyfit(x_coords, y_coords, 1)
            slope = coeffs[0]
            
            # Convert to angle
            angle_deg = np.degrees(np.arctan(slope))
            
            # Normalize for face tilt
            return GeometryUtils.normalize_angle(angle_deg, face_tilt)
            
        except:
            return 0.0
    
    @staticmethod
    def compute_lid_curvature_profile(eye_landmarks: np.ndarray) -> Dict[str, float]:
        """
        Compute detailed curvature profile of eyelids.
        
        Args:
            eye_landmarks: Eye landmark coordinates
            
        Returns:
            Dictionary containing curvature metrics
        """
        try:
            # Separate upper and lower lid landmarks
            # Sort by x-coordinate to ensure proper ordering
            sorted_indices = np.argsort(eye_landmarks[:, 0])
            sorted_landmarks = eye_landmarks[sorted_indices]
            
            # Split into upper and lower parts based on y-coordinate
            center_y = np.mean(sorted_landmarks[:, 1])
            upper_lid = sorted_landmarks[sorted_landmarks[:, 1] <= center_y]
            lower_lid = sorted_landmarks[sorted_landmarks[:, 1] > center_y]
            
            # Compute curvatures
            upper_curvatures = GeometryUtils.compute_curvature(upper_lid)
            lower_curvatures = GeometryUtils.compute_curvature(lower_lid)
            
            return {
                "upper_lid_mean_curvature": np.mean(upper_curvatures) if len(upper_curvatures) > 0 else 0.0,
                "upper_lid_max_curvature": np.max(upper_curvatures) if len(upper_curvatures) > 0 else 0.0,
                "lower_lid_mean_curvature": np.mean(lower_curvatures) if len(lower_curvatures) > 0 else 0.0,
                "lower_lid_max_curvature": np.max(lower_curvatures) if len(lower_curvatures) > 0 else 0.0,
                "curvature_asymmetry": abs(np.mean(upper_curvatures) - np.mean(lower_curvatures)) if len(upper_curvatures) > 0 and len(lower_curvatures) > 0 else 0.0
            }
            
        except:
            return {
                "upper_lid_mean_curvature": 0.0,
                "upper_lid_max_curvature": 0.0,
                "lower_lid_mean_curvature": 0.0,
                "lower_lid_max_curvature": 0.0,
                "curvature_asymmetry": 0.0
            }
    
    @staticmethod
    def compute_geometric_ratios(eye_landmarks: np.ndarray, face_landmarks: Optional[np.ndarray] = None) -> Dict[str, float]:
        """
        Compute geometric ratios for adaptive thresholding.
        
        Args:
            eye_landmarks: Eye landmark coordinates
            face_landmarks: Full face landmarks for context
            
        Returns:
            Dictionary of geometric ratios
        """
        ratios = {}
        
        try:
            # Basic eye dimensions
            min_x, max_x = np.min(eye_landmarks[:, 0]), np.max(eye_landmarks[:, 0])
            min_y, max_y = np.min(eye_landmarks[:, 1]), np.max(eye_landmarks[:, 1])
            
            eye_width = max_x - min_x
            eye_height = max_y - min_y
            
            ratios["aspect_ratio"] = eye_height / eye_width if eye_width > 0 else 0.0
            
            # Eye area approximation (ellipse area)
            eye_area = np.pi * (eye_width / 2) * (eye_height / 2)
            ratios["eye_area"] = eye_area
            
            if face_landmarks is not None and len(face_landmarks) > 100:
                # Face context ratios
                face_width = np.max(face_landmarks[:, 0]) - np.min(face_landmarks[:, 0])
                face_height = np.max(face_landmarks[:, 1]) - np.min(face_landmarks[:, 1])
                
                ratios["eye_to_face_width"] = eye_width / face_width if face_width > 0 else 0.0
                ratios["eye_to_face_height"] = eye_height / face_height if face_height > 0 else 0.0
                
                # Eye position in face
                eye_center_x = (min_x + max_x) / 2
                face_center_x = (np.min(face_landmarks[:, 0]) + np.max(face_landmarks[:, 0])) / 2
                
                ratios["eye_horizontal_position"] = (eye_center_x - face_center_x) / face_width if face_width > 0 else 0.0
            
        except:
            # Return default ratios on error
            pass
            
        return ratios
