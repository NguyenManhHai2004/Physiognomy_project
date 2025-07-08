"""
Geometric utility functions for eye feature analysis.

This module provides mathematical helper functions for:
- Ellipse fitting and analysis
- Angle computations and normalizations  
- Coordinate transformations
- Face tilt corrections
"""

import numpy as np
from typing import Tuple, List, Optional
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
