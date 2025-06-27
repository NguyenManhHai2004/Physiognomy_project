"""
MediaPipe landmark extraction wrapper.

Provides a clean interface for extracting facial landmarks using MediaPipe Face Mesh.
Handles initialization, processing, and landmark validation.
"""

import numpy as np
import cv2
import mediapipe as mp
from typing import Optional, Tuple, Union
import logging
from pathlib import Path


class LandmarkExtractor:
    """
    Wrapper class for MediaPipe Face Mesh landmark extraction.
    
    Provides robust landmark extraction with error handling and validation.
    """
    
    def __init__(self, 
                 max_num_faces: int = 1,
                 refine_landmarks: bool = True,
                 min_detection_confidence: float = 0.3,  # Lowered for better detection
                 min_tracking_confidence: float = 0.3,   # Lowered for better detection
                 static_image_mode: bool = True):        # Added for single images
        """
        Initialize MediaPipe landmark extractor.
        
        Args:
            max_num_faces: Maximum number of faces to detect
            refine_landmarks: Whether to refine landmarks around eyes and lips
            min_detection_confidence: Minimum confidence for face detection
            min_tracking_confidence: Minimum confidence for landmark tracking
            static_image_mode: Process each image independently (better for photos)
        """
        self.mp_face_mesh = mp.solutions.face_mesh
        self.mp_drawing = mp.solutions.drawing_utils
        self.mp_drawing_styles = mp.solutions.drawing_styles
        
        # Store initialization parameters for fallback attempts
        self.init_params = {
            'max_num_faces': max_num_faces,
            'refine_landmarks': refine_landmarks,
            'min_detection_confidence': min_detection_confidence,
            'min_tracking_confidence': min_tracking_confidence,
            'static_image_mode': static_image_mode
        }
        
        # Primary face mesh instance
        self.face_mesh = self.mp_face_mesh.FaceMesh(
            max_num_faces=max_num_faces,
            refine_landmarks=refine_landmarks,
            min_detection_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence,
            static_image_mode=static_image_mode
        )
        
        # Fallback face mesh with more lenient settings
        self.face_mesh_fallback = self.mp_face_mesh.FaceMesh(
            max_num_faces=max_num_faces,
            refine_landmarks=False,  # Disable refinement for fallback
            min_detection_confidence=0.1,  # Very low threshold
            min_tracking_confidence=0.1,
            static_image_mode=True
        )
        
        self.logger = logging.getLogger(__name__)
        
        # MediaPipe eye landmark indices
        self.LEFT_EYE_INDICES = [
            33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246
        ]
        
        self.RIGHT_EYE_INDICES = [
            362, 382, 381, 380, 374, 373, 390, 249, 263, 466, 388, 387, 386, 385, 384, 398
        ]
        
    def extract_from_image(self, image_path: Union[str, Path]) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
        """
        Extract landmarks from image file.
        
        Args:
            image_path: Path to image file
            
        Returns:
            Tuple of (face_landmarks, left_eye_landmarks, right_eye_landmarks, original_image)
            Returns None if extraction fails
        """
        try:
            # Load image
            image = cv2.imread(str(image_path))
            if image is None:
                self.logger.error(f"Failed to load image: {image_path}")
                return None
                
            return self.extract_from_array(image)
            
        except Exception as e:
            self.logger.error(f"Image extraction failed: {e}")
            return None
    
    def extract_from_array(self, image: np.ndarray) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
        """
        Extract landmarks from image array with multiple strategies for better detection.
        
        Args:
            image: Input image as numpy array (BGR format)
            
        Returns:
            Tuple of (face_landmarks, left_eye_landmarks, right_eye_landmarks, original_image)
            Returns None if extraction fails
        """
        try:
            # Validate input image
            if not self._validate_image(image):
                return None
            
            # Strategy 1: Try with original image
            result = self._extract_with_preprocessing(image, "original")
            if result is not None:
                return result
            
            # Strategy 2: Try with enhanced contrast
            result = self._extract_with_preprocessing(image, "contrast")
            if result is not None:
                self.logger.info("Landmarks detected with contrast enhancement")
                return result
            
            # Strategy 3: Try with histogram equalization
            result = self._extract_with_preprocessing(image, "histogram")
            if result is not None:
                self.logger.info("Landmarks detected with histogram equalization")
                return result
            
            # Strategy 4: Try with brightness adjustment
            result = self._extract_with_preprocessing(image, "brightness")
            if result is not None:
                self.logger.info("Landmarks detected with brightness adjustment")
                return result
              # Strategy 5: Try with resized image (if very small or very large)
            result = self._extract_with_preprocessing(image, "resize")
            if result is not None:
                self.logger.info("Landmarks detected with image resizing")
                return result
            
            # Strategy 6: Try with fallback model (more lenient settings)
            result = self._extract_with_fallback_model(image)
            if result is not None:
                self.logger.info("Landmarks detected with fallback model")
                return result
            
            self.logger.warning("All extraction strategies failed")
            return None
            
        except Exception as e:
            self.logger.error(f"Landmark extraction failed: {e}")
            return None
    
    def _validate_image(self, image: np.ndarray) -> bool:
        """
        Validate input image array with more flexible criteria.
        
        Args:
            image: Input image array
            
        Returns:
            True if valid, False otherwise
        """
        if image is None:
            return False
            
        if not isinstance(image, np.ndarray):
            return False
            
        # Support both color and grayscale images
        if len(image.shape) not in [2, 3]:
            return False
            
        # If grayscale, convert to 3-channel for MediaPipe
        if len(image.shape) == 2:
            return True  # Will be handled in preprocessing
            
        if image.shape[2] not in [1, 3, 4]:  # Support RGB, BGR, RGBA
            return False
            
        # More flexible minimum size (MediaPipe can handle smaller images)
        if image.shape[0] < 20 or image.shape[1] < 20:
            return False
            
        # Check for reasonable maximum size (prevent memory issues)
        if image.shape[0] > 5000 or image.shape[1] > 5000:
            self.logger.warning("Very large image detected, may cause memory issues")
            
        return True
    
    def _landmarks_to_array(self, landmarks, image_shape: Tuple[int, int, int]) -> np.ndarray:
        """
        Convert MediaPipe landmarks to numpy array.
        
        Args:
            landmarks: MediaPipe landmark object
            image_shape: Shape of the original image (height, width, channels)
            
        Returns:
            Numpy array of landmark coordinates
        """
        height, width = image_shape[:2]
        
        # Extract normalized coordinates and convert to pixel coordinates
        landmark_array = []
        
        for landmark in landmarks.landmark:
            x = landmark.x * width
            y = landmark.y * height
            landmark_array.append([x, y])
            
        return np.array(landmark_array)
    
    def _extract_eye_landmarks(self, landmarks_array: np.ndarray, eye_type: str) -> np.ndarray:
        """
        Extract eye-specific landmarks from full face landmarks.
        
        Args:
            landmarks_array: Full face landmarks array
            eye_type: "left" or "right"
            
        Returns:
            Eye-specific landmarks array
        """
        if eye_type == "left":
            indices = self.LEFT_EYE_INDICES
        elif eye_type == "right":
            indices = self.RIGHT_EYE_INDICES
        else:
            raise ValueError("eye_type must be 'left' or 'right'")
            
        # Filter indices that exist in landmarks
        valid_indices = [idx for idx in indices if idx < len(landmarks_array)]
        
        if not valid_indices:
            self.logger.warning(f"No valid {eye_type} eye landmarks found")
            return np.array([]).reshape(0, 2)
            
        return landmarks_array[valid_indices]
    
    def _validate_landmarks(self, face_landmarks: np.ndarray, 
                           left_eye_landmarks: np.ndarray, 
                           right_eye_landmarks: np.ndarray) -> bool:
        """
        Validate extracted landmarks.
        
        Args:
            face_landmarks: Full face landmarks
            left_eye_landmarks: Left eye landmarks
            right_eye_landmarks: Right eye landmarks
            
        Returns:
            True if valid, False otherwise
        """
        # Check face landmarks
        if len(face_landmarks) < 100:  # Minimum expected landmarks
            return False
            
        # Check eye landmarks
        if len(left_eye_landmarks) < 5 or len(right_eye_landmarks) < 5:
            return False
            
        # Check for invalid coordinates
        for landmarks in [face_landmarks, left_eye_landmarks, right_eye_landmarks]:
            if np.any(np.isnan(landmarks)) or np.any(np.isinf(landmarks)):
                return False
                
            # Check for reasonable coordinate ranges
            if np.any(landmarks < 0) or np.any(landmarks > 10000):
                return False
                
        return True
    
    def visualize_landmarks(self, image: np.ndarray, 
                           face_landmarks: Optional[np.ndarray] = None,
                           left_eye_landmarks: Optional[np.ndarray] = None,
                           right_eye_landmarks: Optional[np.ndarray] = None,
                           save_path: Optional[str] = None) -> np.ndarray:
        """
        Visualize landmarks on image for debugging.
        
        Args:
            image: Original image
            face_landmarks: Face landmarks to draw (optional)
            left_eye_landmarks: Left eye landmarks to draw (optional)
            right_eye_landmarks: Right eye landmarks to draw (optional)
            save_path: Path to save visualization (optional)
            
        Returns:
            Image with landmarks drawn
        """
        try:
            vis_image = image.copy()
            
            # Draw face landmarks
            if face_landmarks is not None:
                for point in face_landmarks:
                    cv2.circle(vis_image, (int(point[0]), int(point[1])), 1, (0, 255, 0), -1)
            
            # Draw left eye landmarks
            if left_eye_landmarks is not None:
                for point in left_eye_landmarks:
                    cv2.circle(vis_image, (int(point[0]), int(point[1])), 2, (255, 0, 0), -1)
            
            # Draw right eye landmarks
            if right_eye_landmarks is not None:
                for point in right_eye_landmarks:
                    cv2.circle(vis_image, (int(point[0]), int(point[1])), 2, (0, 0, 255), -1)
            
            # Save if path provided
            if save_path:
                cv2.imwrite(save_path, vis_image)
                
            return vis_image
            
        except Exception as e:
            self.logger.error(f"Landmark visualization failed: {e}")
            return image
    
    def get_eye_landmark_indices(self, eye_type: str) -> list:
        """
        Get MediaPipe landmark indices for specified eye.
        
        Args:
            eye_type: "left" or "right"
            
        Returns:
            List of landmark indices
        """
        if eye_type == "left":
            return self.LEFT_EYE_INDICES.copy()
        elif eye_type == "right":
            return self.RIGHT_EYE_INDICES.copy()
        else:
            raise ValueError("eye_type must be 'left' or 'right'")
    
    def cleanup(self):
        """Clean up MediaPipe resources."""
        try:
            if hasattr(self, 'face_mesh'):
                self.face_mesh.close()
            if hasattr(self, 'face_mesh_fallback'):
                self.face_mesh_fallback.close()
        except Exception as e:
            self.logger.debug(f"Cleanup warning: {e}")
    
    def _extract_with_preprocessing(self, image: np.ndarray, strategy: str) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
        """
        Extract landmarks with specific preprocessing strategy.
        
        Args:
            image: Input image
            strategy: Preprocessing strategy ("original", "contrast", "histogram", "brightness", "resize")
            
        Returns:
            Extraction result or None if failed
        """
        try:
            # Apply preprocessing based on strategy
            processed_image = self._preprocess_image(image, strategy)
            if processed_image is None:
                return None
            
            # Convert BGR to RGB (MediaPipe requirement)
            rgb_image = cv2.cvtColor(processed_image, cv2.COLOR_BGR2RGB)
            
            # Process image with primary model
            results = self.face_mesh.process(rgb_image)
            
            if not results.multi_face_landmarks:
                return None
                
            # Extract first face (assuming single face)
            face_landmarks = results.multi_face_landmarks[0]
            
            # Convert to numpy array
            landmarks_array = self._landmarks_to_array(face_landmarks, processed_image.shape)
            
            # Extract eye-specific landmarks
            left_eye_landmarks = self._extract_eye_landmarks(landmarks_array, "left")
            right_eye_landmarks = self._extract_eye_landmarks(landmarks_array, "right")
            
            # Validate extracted landmarks
            if not self._validate_landmarks(landmarks_array, left_eye_landmarks, right_eye_landmarks):
                return None
                
            return landmarks_array, left_eye_landmarks, right_eye_landmarks, image
            
        except Exception as e:
            self.logger.debug(f"Preprocessing strategy '{strategy}' failed: {e}")
            return None
    
    def _extract_with_fallback_model(self, image: np.ndarray) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
        """
        Extract landmarks using fallback model with very lenient settings.
        
        Args:
            image: Input image
            
        Returns:
            Extraction result or None if failed
        """
        try:
            # Convert BGR to RGB
            rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            
            # Process with fallback model
            results = self.face_mesh_fallback.process(rgb_image)
            
            if not results.multi_face_landmarks:
                return None
                
            # Extract first face
            face_landmarks = results.multi_face_landmarks[0]
            
            # Convert to numpy array
            landmarks_array = self._landmarks_to_array(face_landmarks, image.shape)
            
            # Extract eye-specific landmarks
            left_eye_landmarks = self._extract_eye_landmarks(landmarks_array, "left")
            right_eye_landmarks = self._extract_eye_landmarks(landmarks_array, "right")
            
            # More lenient validation for fallback
            if not self._validate_landmarks_lenient(landmarks_array, left_eye_landmarks, right_eye_landmarks):
                return None
                
            return landmarks_array, left_eye_landmarks, right_eye_landmarks, image
            
        except Exception as e:
            self.logger.debug(f"Fallback model failed: {e}")
            return None
    
    def _preprocess_image(self, image: np.ndarray, strategy: str) -> Optional[np.ndarray]:
        """
        Apply preprocessing strategy to improve landmark detection.
        
        Args:
            image: Input image
            strategy: Preprocessing strategy
            
        Returns:
            Preprocessed image or None if failed
        """
        try:
            if strategy == "original":
                return image.copy()
            
            elif strategy == "contrast":
                # Enhance contrast using CLAHE
                lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
                l, a, b = cv2.split(lab)
                clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
                l = clahe.apply(l)
                enhanced = cv2.merge([l, a, b])
                return cv2.cvtColor(enhanced, cv2.COLOR_LAB2BGR)
            
            elif strategy == "histogram":
                # Histogram equalization
                yuv = cv2.cvtColor(image, cv2.COLOR_BGR2YUV)
                yuv[:, :, 0] = cv2.equalizeHist(yuv[:, :, 0])
                return cv2.cvtColor(yuv, cv2.COLOR_YUV2BGR)
            
            elif strategy == "brightness":
                # Adjust brightness and contrast
                alpha = 1.2  # Contrast control (1.0-3.0)
                beta = 30    # Brightness control (0-100)
                adjusted = cv2.convertScaleAbs(image, alpha=alpha, beta=beta)
                return adjusted
            
            elif strategy == "resize":
                # Resize image to optimal size for MediaPipe
                h, w = image.shape[:2]
                target_size = 640  # Good balance between quality and processing speed
                
                if max(h, w) < 300:
                    # Upscale small images
                    scale = target_size / max(h, w)
                    new_w, new_h = int(w * scale), int(h * scale)
                    resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_CUBIC)
                elif max(h, w) > 1200:
                    # Downscale large images
                    scale = target_size / max(h, w)
                    new_w, new_h = int(w * scale), int(h * scale)
                    resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)
                else:
                    resized = image.copy()
                
                return resized
            
            else:
                return image.copy()
                
        except Exception as e:
            self.logger.debug(f"Preprocessing failed for strategy '{strategy}': {e}")
            return None
    
    def _validate_landmarks_lenient(self, face_landmarks: np.ndarray, 
                                   left_eye_landmarks: np.ndarray, 
                                   right_eye_landmarks: np.ndarray) -> bool:
        """
        More lenient landmark validation for fallback extraction.
        
        Args:
            face_landmarks: Full face landmarks
            left_eye_landmarks: Left eye landmarks
            right_eye_landmarks: Right eye landmarks
            
        Returns:
            True if valid, False otherwise
        """
        # More lenient checks
        if len(face_landmarks) < 50:  # Lower minimum
            return False
            
        # Require fewer eye landmarks
        if len(left_eye_landmarks) < 3 or len(right_eye_landmarks) < 3:
            return False
            
        # Check for invalid coordinates
        for landmarks in [face_landmarks, left_eye_landmarks, right_eye_landmarks]:
            if np.any(np.isnan(landmarks)) or np.any(np.isinf(landmarks)):
                return False
                
            # More lenient coordinate ranges
            if np.any(landmarks < -100) or np.any(landmarks > 15000):
                return False
                
        return True
