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
        Handles images of any size/aspect ratio by creating square canvas with proper coordinate mapping.
        
        Args:
            image: Input image as numpy array (BGR format)
            
        Returns:
            Tuple of (face_landmarks, left_eye_landmarks, right_eye_landmarks, original_image)
            All landmarks are mapped back to original image coordinates
            Returns None if extraction fails
        """
        try:
            # Validate input image
            if not self._validate_image(image):
                return None
            
            # Store original image for coordinate mapping
            original_image = image.copy()
            original_shape = image.shape
            
            # Create square canvas to avoid MediaPipe NORM_RECT issues
            square_image, transform_info = self.make_square_canvas(image, target_size=640)
            
            # Strategy 1: Try with square canvas (most robust for MediaPipe)
            result = self._extract_with_square_image(square_image, transform_info, original_image)
            if result is not None:
                return result
            
            # Strategy 2: Try with enhanced contrast on square canvas
            enhanced_square = self._preprocess_image(square_image, "contrast")
            if enhanced_square is not None:
                result = self._extract_with_square_image(enhanced_square, transform_info, original_image)
                if result is not None:
                    self.logger.info("Landmarks detected with contrast enhancement on square canvas")
                    return result
            
            # Strategy 3: Try with histogram equalization on square canvas
            hist_square = self._preprocess_image(square_image, "histogram")
            if hist_square is not None:
                result = self._extract_with_square_image(hist_square, transform_info, original_image)
                if result is not None:
                    self.logger.info("Landmarks detected with histogram equalization on square canvas")
                    return result
            
            # Strategy 4: Try with brightness adjustment on square canvas
            bright_square = self._preprocess_image(square_image, "brightness")
            if bright_square is not None:
                result = self._extract_with_square_image(bright_square, transform_info, original_image)
                if result is not None:
                    self.logger.info("Landmarks detected with brightness adjustment on square canvas")
                    return result
            
            # Strategy 5: Fallback to original preprocessing methods with careful resizing
            result = self._extract_with_preprocessing(image, "resize_careful")
            if result is not None:
                self.logger.info("Landmarks detected with careful resizing")
                return result
            
            # Strategy 6: Try with fallback model on square canvas
            result = self._extract_with_fallback_model_square(square_image, transform_info, original_image)
            if result is not None:
                self.logger.info("Landmarks detected with fallback model on square canvas")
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
            face_landmarks: Face landmarks to draw (optional) - should be in original image coordinates
            left_eye_landmarks: Left eye landmarks to draw (optional) - should be in original image coordinates
            right_eye_landmarks: Right eye landmarks to draw (optional) - should be in original image coordinates
            save_path: Path to save visualization (optional)
            
        Returns:
            Image with landmarks drawn
        """
        try:
            vis_image = image.copy()
            img_height, img_width = vis_image.shape[:2]
            
            # Draw face landmarks
            if face_landmarks is not None and len(face_landmarks) > 0:
                for point in face_landmarks:
                    x, y = int(np.clip(point[0], 0, img_width - 1)), int(np.clip(point[1], 0, img_height - 1))
                    cv2.circle(vis_image, (x, y), 1, (0, 255, 0), -1)
            
            # Draw left eye landmarks (blue)
            if left_eye_landmarks is not None and len(left_eye_landmarks) > 0:
                for point in left_eye_landmarks:
                    x, y = int(np.clip(point[0], 0, img_width - 1)), int(np.clip(point[1], 0, img_height - 1))
                    cv2.circle(vis_image, (x, y), 2, (255, 0, 0), -1)
            
            # Draw right eye landmarks (red)
            if right_eye_landmarks is not None and len(right_eye_landmarks) > 0:
                for point in right_eye_landmarks:
                    x, y = int(np.clip(point[0], 0, img_width - 1)), int(np.clip(point[1], 0, img_height - 1))
                    cv2.circle(vis_image, (x, y), 2, (0, 0, 255), -1)
            
            # Save if path provided
            if save_path:
                cv2.imwrite(save_path, vis_image)
                self.logger.info(f"Landmark visualization saved to: {save_path}")
                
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
            
            elif strategy == "resize_careful":
                # Careful resizing that maintains aspect ratio and avoids MediaPipe issues
                h, w = image.shape[:2]
                
                # If image is very non-square, create a more balanced aspect ratio
                aspect_ratio = max(w, h) / min(w, h)
                
                if aspect_ratio > 2.0:  # Very non-square
                    # Resize to a more balanced ratio while keeping larger dimension reasonable
                    if w > h:
                        new_w = min(800, w)
                        new_h = max(400, int(h * (new_w / w)))
                    else:
                        new_h = min(800, h) 
                        new_w = max(400, int(w * (new_h / h)))
                    
                    resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)
                    return resized
                else:
                    # Normal aspect ratio, just ensure reasonable size
                    if max(h, w) > 1000:
                        scale = 800 / max(h, w)
                        new_w, new_h = int(w * scale), int(h * scale)
                        resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)
                        return resized
                    else:
                        return image.copy()
            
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
    
    def make_square_canvas(self, image: np.ndarray, target_size: int = 640) -> Tuple[np.ndarray, dict]:
        """
        Create a square canvas with the image centered and aspect ratio preserved.
        This prevents MediaPipe NORM_RECT issues with non-square images.
        
        Args:
            image: Input image
            target_size: Target square canvas size (default 640x640)
            
        Returns:
            Tuple of (square_image, transform_info)
            transform_info contains data needed to map coordinates back to original image
        """
        try:
            original_height, original_width = image.shape[:2]
            
            # Calculate scaling factor to fit image in square canvas
            scale = min(target_size / original_width, target_size / original_height)
            
            # Calculate new dimensions
            new_width = int(original_width * scale)
            new_height = int(original_height * scale)
            
            # Resize image maintaining aspect ratio
            if scale != 1.0:
                resized_image = cv2.resize(image, (new_width, new_height), 
                                         interpolation=cv2.INTER_AREA if scale < 1.0 else cv2.INTER_CUBIC)
            else:
                resized_image = image.copy()
            
            # Create square black canvas
            square_canvas = np.zeros((target_size, target_size, 3), dtype=np.uint8)
            
            # Calculate position to center the resized image
            x_offset = (target_size - new_width) // 2
            y_offset = (target_size - new_height) // 2
            
            # Place resized image on square canvas
            square_canvas[y_offset:y_offset + new_height, x_offset:x_offset + new_width] = resized_image
            
            # Store transformation info for coordinate mapping
            transform_info = {
                'original_width': original_width,
                'original_height': original_height,
                'canvas_size': target_size,
                'scale': scale,
                'x_offset': x_offset,
                'y_offset': y_offset,
                'resized_width': new_width,
                'resized_height': new_height
            }
            
            return square_canvas, transform_info
            
        except Exception as e:
            self.logger.error(f"Failed to create square canvas: {e}")
            # Return original image with identity transform as fallback
            return image, {
                'original_width': image.shape[1],
                'original_height': image.shape[0],
                'canvas_size': min(image.shape[:2]),
                'scale': 1.0,
                'x_offset': 0,
                'y_offset': 0,
                'resized_width': image.shape[1],
                'resized_height': image.shape[0]
            }
    
    def _map_landmarks_to_original(self, landmarks: np.ndarray, transform_info: dict) -> np.ndarray:
        """
        Map landmarks from square canvas coordinates back to original image coordinates.
        
        Args:
            landmarks: Landmarks in square canvas coordinates
            transform_info: Transformation info from make_square_canvas
            
        Returns:
            Landmarks mapped to original image coordinates
        """
        try:
            if len(landmarks) == 0:
                return landmarks
            
            # Extract transformation parameters
            scale = transform_info['scale']
            x_offset = transform_info['x_offset']
            y_offset = transform_info['y_offset']
            
            # Copy landmarks to avoid modifying original
            mapped_landmarks = landmarks.copy()
            
            # Reverse the transformation:
            # 1. Subtract canvas offsets
            mapped_landmarks[:, 0] -= x_offset
            mapped_landmarks[:, 1] -= y_offset
            
            # 2. Scale back to original size
            mapped_landmarks[:, 0] /= scale
            mapped_landmarks[:, 1] /= scale
            
            # Clamp coordinates to image bounds
            mapped_landmarks[:, 0] = np.clip(mapped_landmarks[:, 0], 0, transform_info['original_width'] - 1)
            mapped_landmarks[:, 1] = np.clip(mapped_landmarks[:, 1], 0, transform_info['original_height'] - 1)
            
            return mapped_landmarks
            
        except Exception as e:
            self.logger.error(f"Failed to map landmarks to original coordinates: {e}")
            return landmarks
    
    def _extract_with_square_image(self, square_image: np.ndarray, transform_info: dict, 
                                  original_image: np.ndarray) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
        """
        Extract landmarks from square canvas image and map back to original coordinates.
        
        Args:
            square_image: Square canvas image
            transform_info: Transformation info for coordinate mapping
            original_image: Original image for return
            
        Returns:
            Extraction result with coordinates mapped to original image
        """
        try:
            # Convert BGR to RGB (MediaPipe requirement)
            rgb_image = cv2.cvtColor(square_image, cv2.COLOR_BGR2RGB)
            
            # Process image with primary model
            results = self.face_mesh.process(rgb_image)
            
            if not results.multi_face_landmarks:
                return None
                
            # Extract first face (assuming single face)
            face_landmarks = results.multi_face_landmarks[0]
            
            # Convert to numpy array (in square canvas coordinates)
            landmarks_array = self._landmarks_to_array(face_landmarks, square_image.shape)
            
            # Map landmarks back to original image coordinates
            original_landmarks = self._map_landmarks_to_original(landmarks_array, transform_info)
            
            # Extract eye-specific landmarks
            left_eye_landmarks = self._extract_eye_landmarks(original_landmarks, "left")
            right_eye_landmarks = self._extract_eye_landmarks(original_landmarks, "right")
            
            # Validate extracted landmarks
            if not self._validate_landmarks(original_landmarks, left_eye_landmarks, right_eye_landmarks):
                return None
                
            return original_landmarks, left_eye_landmarks, right_eye_landmarks, original_image
            
        except Exception as e:
            self.logger.debug(f"Square image extraction failed: {e}")
            return None
    
    def _extract_with_fallback_model_square(self, square_image: np.ndarray, transform_info: dict,
                                           original_image: np.ndarray) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
        """
        Extract landmarks using fallback model on square canvas.
        
        Args:
            square_image: Square canvas image
            transform_info: Transformation info for coordinate mapping
            original_image: Original image for return
            
        Returns:
            Extraction result with coordinates mapped to original image
        """
        try:
            # Convert BGR to RGB
            rgb_image = cv2.cvtColor(square_image, cv2.COLOR_BGR2RGB)
            
            # Process with fallback model
            results = self.face_mesh_fallback.process(rgb_image)
            
            if not results.multi_face_landmarks:
                return None
                
            # Extract first face
            face_landmarks = results.multi_face_landmarks[0]
            
            # Convert to numpy array (in square canvas coordinates)
            landmarks_array = self._landmarks_to_array(face_landmarks, square_image.shape)
            
            # Map landmarks back to original image coordinates
            original_landmarks = self._map_landmarks_to_original(landmarks_array, transform_info)
            
            # Extract eye-specific landmarks
            left_eye_landmarks = self._extract_eye_landmarks(original_landmarks, "left")
            right_eye_landmarks = self._extract_eye_landmarks(original_landmarks, "right")
            
            # More lenient validation for fallback
            if not self._validate_landmarks_lenient(original_landmarks, left_eye_landmarks, right_eye_landmarks):
                return None
                
            return original_landmarks, left_eye_landmarks, right_eye_landmarks, original_image
            
        except Exception as e:
            self.logger.debug(f"Fallback model with square image failed: {e}")
            return None
