"""
Advanced Eye Cropper Module using Multiple Detection Techniques

This module provides robust functionality to extract eye regions from face images
using multiple detection methods and advanced preprocessing techniques for
optimal eye region extraction and classification.
"""

import cv2
import numpy as np
import mediapipe as mp
from typing import Dict, Optional, Tuple, Union, List
import torch
import torchvision.transforms as transforms
from PIL import Image, ImageEnhance
import logging
import math
from scipy import ndimage
import warnings
warnings.filterwarnings("ignore", category=UserWarning)

logger = logging.getLogger(__name__)


class AdvancedEyeCropper:
    """
    Advanced eye cropper class using multiple detection methods and sophisticated
    preprocessing for precise eye region extraction from face images.
    """
    
    def __init__(
        self,
        crop_size: int = 224,
        padding_ratio: float = 0.3,
        min_detection_confidence: float = 0.3,  # Lowered for better detection
        min_tracking_confidence: float = 0.3,
        use_face_detection_fallback: bool = True,
        enhance_image: bool = True,
        use_eye_angle_correction: bool = True
    ):
        """
        Initialize the advanced eye cropper.
        
        Args:
            crop_size: Size of the output eye crop (square)
            padding_ratio: Padding around the eye region (ratio of eye width/height)
            min_detection_confidence: Minimum confidence for face detection
            min_tracking_confidence: Minimum confidence for face tracking
            use_face_detection_fallback: Use face detection as fallback
            enhance_image: Apply image enhancement before detection
            use_eye_angle_correction: Correct eye angle based on face orientation
        """
        self.crop_size = crop_size
        self.padding_ratio = padding_ratio
        self.enhance_image = enhance_image
        self.use_eye_angle_correction = use_eye_angle_correction
        
        # Initialize MediaPipe Face Mesh (primary method)
        self.mp_face_mesh = mp.solutions.face_mesh
        self.face_mesh = self.mp_face_mesh.FaceMesh(
            static_image_mode=True,
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence
        )
        
        # Initialize MediaPipe Face Detection (fallback method)
        if use_face_detection_fallback:
            self.mp_face_detection = mp.solutions.face_detection
            self.face_detection = self.mp_face_detection.FaceDetection(
                model_selection=1,  # 1 for better accuracy, 0 for speed
                min_detection_confidence=0.1  # Very low threshold for fallback
            )
        else:
            self.face_detection = None
        
        # Enhanced eye landmark indices for MediaPipe Face Mesh (468 landmarks)
        # More comprehensive eye region landmarks
        self.LEFT_EYE_INDICES = [
            # Main eye contour
            33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246,
            # Additional landmarks for better region coverage
            130, 25, 110, 24, 23, 22, 26, 112, 243, 190, 56, 28, 27, 29, 30, 247,
            # Inner eye corners and tear duct
            133, 173, 157, 158, 159, 160, 161, 246
        ]
        
        self.RIGHT_EYE_INDICES = [
            # Main eye contour  
            362, 398, 384, 385, 386, 387, 388, 466, 263, 249, 390, 373, 374, 380, 381, 382,
            # Additional landmarks for better region coverage
            359, 255, 339, 254, 253, 252, 256, 341, 463, 414, 286, 258, 257, 259, 260, 467,
            # Inner eye corners and tear duct
            362, 398, 384, 385, 386, 387, 388, 466
        ]
        
        # Eye center landmarks for angle calculation
        self.LEFT_EYE_CENTER = [468 - 6, 468 - 18]  # Approximate center landmarks
        self.RIGHT_EYE_CENTER = [468 - 6, 468 - 18]
        
        # Preprocessing transform for model input with advanced augmentation
        self.preprocess_transform = transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize((crop_size, crop_size), interpolation=transforms.InterpolationMode.BICUBIC),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],  # ImageNet means
                std=[0.229, 0.224, 0.225]   # ImageNet stds
            )
        ])
        
        logger.info(f"AdvancedEyeCropper initialized with crop_size={crop_size}, padding_ratio={padding_ratio}")
        logger.info(f"Advanced features: enhance_image={enhance_image}, eye_angle_correction={use_eye_angle_correction}")
    
    def _enhance_image(self, image: np.ndarray) -> np.ndarray:
        """
        Apply advanced image enhancement techniques for better face detection.
        
        Args:
            image: Input image
            
        Returns:
            Enhanced image
        """
        if not self.enhance_image:
            return image
        
        try:
            # Convert to PIL for enhancement
            pil_image = Image.fromarray(image)
            
            # Apply contrast enhancement
            enhancer = ImageEnhance.Contrast(pil_image)
            pil_image = enhancer.enhance(1.2)
            
            # Apply sharpness enhancement
            enhancer = ImageEnhance.Sharpness(pil_image)
            pil_image = enhancer.enhance(1.1)
            
            # Apply brightness adjustment if image is too dark
            enhancer = ImageEnhance.Brightness(pil_image)
            # Calculate average brightness
            grayscale = pil_image.convert('L')
            avg_brightness = np.array(grayscale).mean()
            
            if avg_brightness < 100:  # Image is too dark
                brightness_factor = min(1.3, 120 / avg_brightness)
                pil_image = enhancer.enhance(brightness_factor)
            
            # Convert back to numpy
            enhanced = np.array(pil_image)
            
            # Apply CLAHE (Contrast Limited Adaptive Histogram Equalization)
            lab = cv2.cvtColor(enhanced, cv2.COLOR_RGB2LAB)
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
            lab[:, :, 0] = clahe.apply(lab[:, :, 0])
            enhanced = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
            
            logger.debug("Image enhancement applied successfully")
            return enhanced
            
        except Exception as e:
            logger.warning(f"Image enhancement failed: {e}, using original image")
            return image
    
    def _detect_face_fallback(self, image: np.ndarray) -> Optional[Tuple[int, int, int, int]]:
        """
        Fallback face detection using MediaPipe Face Detection.
        
        Args:
            image: Input image
            
        Returns:
            Face bounding box (x_min, y_min, x_max, y_max) or None
        """
        if self.face_detection is None:
            return None
        
        try:
            results = self.face_detection.process(image)
            
            if results.detections:
                detection = results.detections[0]  # Get first detection
                bbox = detection.location_data.relative_bounding_box
                
                height, width = image.shape[:2]
                x_min = int(bbox.xmin * width)
                y_min = int(bbox.ymin * height)
                x_max = int((bbox.xmin + bbox.width) * width)
                y_max = int((bbox.ymin + bbox.height) * height)
                
                logger.info("Face detected using fallback method")
                return (x_min, y_min, x_max, y_max)
            
            return None
            
        except Exception as e:
            logger.warning(f"Fallback face detection failed: {e}")
            return None
    
    def _estimate_eye_regions_from_face(
        self, 
        image: np.ndarray, 
        face_bbox: Tuple[int, int, int, int]
    ) -> Optional[Dict[str, Dict]]:
        """
        Estimate eye regions based on face bounding box when landmarks fail.
        
        Args:
            image: Input image
            face_bbox: Face bounding box
            
        Returns:
            Estimated eye regions
        """
        try:
            x_min, y_min, x_max, y_max = face_bbox
            face_width = x_max - x_min
            face_height = y_max - y_min
            
            # Estimate eye positions based on facial proportions
            # Eyes are typically located at about 1/3 from top and 1/4 from sides
            eye_y = y_min + int(face_height * 0.35)
            eye_height = int(face_height * 0.15)
            eye_width = int(face_width * 0.2)
            
            # Left eye (from image perspective)
            left_eye_x = x_min + int(face_width * 0.25)
            left_bbox = (
                left_eye_x - eye_width // 2,
                eye_y - eye_height // 2,
                left_eye_x + eye_width // 2,
                eye_y + eye_height // 2
            )
            
            # Right eye (from image perspective)
            right_eye_x = x_min + int(face_width * 0.75)
            right_bbox = (
                right_eye_x - eye_width // 2,
                eye_y - eye_height // 2,
                right_eye_x + eye_width // 2,
                eye_y + eye_height // 2
            )
            
            # Ensure bounding boxes are within image bounds
            height, width = image.shape[:2]
            
            def clip_bbox(bbox):
                return (
                    max(0, bbox[0]),
                    max(0, bbox[1]),
                    min(width, bbox[2]),
                    min(height, bbox[3])
                )
            
            left_bbox = clip_bbox(left_bbox)
            right_bbox = clip_bbox(right_bbox)
            
            # Extract eye regions
            left_eye_crop = self._crop_and_resize_eye(image, left_bbox)
            right_eye_crop = self._crop_and_resize_eye(image, right_bbox)
            
            eye_data = {
                'left_eye': {
                    'image': left_eye_crop,
                    'bbox': left_bbox,
                    'landmarks': None,  # No landmarks available
                    'method': 'estimated'
                },
                'right_eye': {
                    'image': right_eye_crop,
                    'bbox': right_bbox,
                    'landmarks': None,  # No landmarks available
                    'method': 'estimated'
                }
            }
            
            logger.info("Eye regions estimated from face bounding box")
            return eye_data
            
        except Exception as e:
            logger.error(f"Eye region estimation failed: {e}")
            return None
    
    def _get_eye_bbox(
        self,
        landmarks: np.ndarray,
        eye_indices: list,
        image_shape: Tuple[int, int],
        apply_angle_correction: bool = True
    ) -> Tuple[int, int, int, int]:
        """
        Get precise bounding box for eye region with optional angle correction.
        
        Args:
            landmarks: Array of facial landmarks
            eye_indices: Indices of eye landmarks
            image_shape: Shape of the image (height, width)
            apply_angle_correction: Whether to apply eye angle correction
            
        Returns:
            Tuple of (x_min, y_min, x_max, y_max)
        """
        height, width = image_shape[:2]
        
        # Get eye landmarks
        eye_landmarks = landmarks[eye_indices]
        
        # Calculate bounding box with enhanced precision
        x_coords = eye_landmarks[:, 0] * width
        y_coords = eye_landmarks[:, 1] * height
        
        # Use percentile-based bounding box for robustness
        x_min, x_max = np.percentile(x_coords, [5, 95])
        y_min, y_max = np.percentile(y_coords, [5, 95])
        
        x_min, x_max = int(x_min), int(x_max)
        y_min, y_max = int(y_min), int(y_max)
        
        # Calculate eye angle for correction
        if apply_angle_correction and self.use_eye_angle_correction:
            try:
                # Get eye corners for angle calculation
                eye_left = np.array([x_coords[0], y_coords[0]])
                eye_right = np.array([x_coords[-1], y_coords[-1]])
                
                # Calculate angle
                eye_vector = eye_right - eye_left
                angle = np.arctan2(eye_vector[1], eye_vector[0])
                
                # Apply rotation matrix to extend bbox if needed
                if abs(angle) > 0.1:  # Significant rotation
                    cos_a, sin_a = np.cos(angle), np.sin(angle)
                    
                    # Extend bbox to account for rotation
                    extra_padding = int(max(x_max - x_min, y_max - y_min) * 0.1)
                    x_min -= extra_padding
                    x_max += extra_padding
                    y_min -= extra_padding
                    y_max += extra_padding
                    
            except Exception as e:
                logger.debug(f"Angle correction failed: {e}")
        
        # Add intelligent padding based on eye size
        eye_width = x_max - x_min
        eye_height = y_max - y_min
        
        # Adaptive padding: larger for smaller eyes, smaller for larger eyes
        base_padding_x = max(int(eye_width * self.padding_ratio), 10)
        base_padding_y = max(int(eye_height * self.padding_ratio), 10)
        
        # Ensure minimum eye region size
        min_eye_size = 40
        if eye_width < min_eye_size:
            extra_padding_x = (min_eye_size - eye_width) // 2
            base_padding_x += extra_padding_x
        
        if eye_height < min_eye_size:
            extra_padding_y = (min_eye_size - eye_height) // 2
            base_padding_y += extra_padding_y
        
        # Apply padding
        x_min = max(0, x_min - base_padding_x)
        y_min = max(0, y_min - base_padding_y)
        x_max = min(width, x_max + base_padding_x)
        y_max = min(height, y_max + base_padding_y)
        
        # Ensure square-ish aspect ratio for better model performance
        bbox_width = x_max - x_min
        bbox_height = y_max - y_min
        
        if bbox_width > bbox_height * 1.5:  # Too wide
            excess = bbox_width - bbox_height
            y_min = max(0, y_min - excess // 4)
            y_max = min(height, y_max + excess // 4)
        elif bbox_height > bbox_width * 1.5:  # Too tall
            excess = bbox_height - bbox_width
            x_min = max(0, x_min - excess // 4)
            x_max = min(width, x_max + excess // 4)
        
        return x_min, y_min, x_max, y_max
    
    def _crop_and_resize_eye(
        self,
        image: np.ndarray,
        bbox: Tuple[int, int, int, int],
        apply_enhancement: bool = True
    ) -> np.ndarray:
        """
        Crop and resize eye region with advanced preprocessing.
        
        Args:
            image: Input image
            bbox: Bounding box (x_min, y_min, x_max, y_max)
            apply_enhancement: Whether to apply enhancement to eye crop
            
        Returns:
            Cropped and resized eye image
        """
        x_min, y_min, x_max, y_max = bbox
        
        # Crop the eye region
        eye_crop = image[y_min:y_max, x_min:x_max]
        
        if eye_crop.size == 0:
            # Return black image if crop is empty
            logger.warning("Empty eye crop, returning blank image")
            return np.zeros((self.crop_size, self.crop_size, 3), dtype=np.uint8)
        
        # Apply enhancement to eye crop if enabled
        if apply_enhancement:
            try:
                # Convert to PIL for enhancement
                pil_crop = Image.fromarray(eye_crop)
                
                # Enhance contrast specifically for eye region
                enhancer = ImageEnhance.Contrast(pil_crop)
                pil_crop = enhancer.enhance(1.15)
                
                # Enhance sharpness for better eyelid details
                enhancer = ImageEnhance.Sharpness(pil_crop)
                pil_crop = enhancer.enhance(1.2)
                
                eye_crop = np.array(pil_crop)
                
            except Exception as e:
                logger.debug(f"Eye crop enhancement failed: {e}")
        
        # Use high-quality interpolation for resizing
        eye_resized = cv2.resize(
            eye_crop, 
            (self.crop_size, self.crop_size),
            interpolation=cv2.INTER_CUBIC
        )
        
        return eye_resized
    
    def extract_eyes(
        self,
        image: Union[np.ndarray, str]
    ) -> Optional[Dict[str, Dict]]:
        """
        Extract both eye regions using advanced multi-method approach.
        
        Args:
            image: Input face image (numpy array or path to image file)
            
        Returns:
            Dictionary containing left and right eye data, or None if no face detected
            Format: {
                'left_eye': {
                    'image': np.ndarray,     # Eye crop image
                    'bbox': tuple,           # Bounding box coordinates
                    'landmarks': np.ndarray, # Eye landmarks (if available)
                    'method': str,           # Detection method used
                    'quality_score': float  # Quality assessment
                },
                'right_eye': { ... }
            }
        """
        # Load image if path is provided
        if isinstance(image, str):
            image = cv2.imread(image)
            if image is None:
                logger.error(f"Could not load image from path: {image}")
                return None
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # Ensure image is in RGB format
        if len(image.shape) != 3 or image.shape[2] != 3:
            logger.error(f"Invalid image format: {image.shape}")
            return None
        
        original_image = image.copy()
        
        # Step 1: Apply image enhancement
        enhanced_image = self._enhance_image(image)
        
        # Step 2: Try primary method - MediaPipe Face Mesh
        logger.debug("Attempting MediaPipe Face Mesh detection...")
        eye_data = self._extract_eyes_with_landmarks(enhanced_image)
        
        if eye_data is not None:
            logger.info("Eye extraction successful using MediaPipe Face Mesh")
            return eye_data
        
        # Step 3: Try with original (non-enhanced) image
        logger.debug("Retrying with original image...")
        eye_data = self._extract_eyes_with_landmarks(original_image)
        
        if eye_data is not None:
            logger.info("Eye extraction successful using original image")
            return eye_data
        
        # Step 4: Fallback to face detection + estimation
        logger.debug("Attempting fallback face detection method...")
        face_bbox = self._detect_face_fallback(enhanced_image)
        
        if face_bbox is None:
            face_bbox = self._detect_face_fallback(original_image)
        
        if face_bbox is not None:
            eye_data = self._estimate_eye_regions_from_face(original_image, face_bbox)
            if eye_data is not None:
                logger.info("Eye extraction successful using face detection fallback")
                return eye_data
        
        # Step 5: Last resort - use center-based estimation
        logger.debug("Attempting center-based estimation...")
        eye_data = self._estimate_eyes_center_based(original_image)
        
        if eye_data is not None:
            logger.info("Eye extraction successful using center-based estimation")
            return eye_data
        
        logger.error("All eye extraction methods failed")
        return None
    
    def _extract_eyes_with_landmarks(self, image: np.ndarray) -> Optional[Dict[str, Dict]]:
        """
        Extract eyes using MediaPipe Face Mesh landmarks.
        
        Args:
            image: Input image
            
        Returns:
            Eye data dictionary or None
        """
        try:
            # Detect face landmarks
            results = self.face_mesh.process(image)
            
            if not results.multi_face_landmarks:
                return None
            
            # Get the first (and should be only) face
            face_landmarks = results.multi_face_landmarks[0]
            
            # Convert landmarks to numpy array
            landmarks = np.array([
                [landmark.x, landmark.y, landmark.z] 
                for landmark in face_landmarks.landmark
            ])
            
            # Extract both eyes
            eye_data = {}
            
            # Left eye (from image perspective, which is subject's right eye)
            try:
                left_bbox = self._get_eye_bbox(
                    landmarks, self.LEFT_EYE_INDICES, image.shape
                )
                left_eye_crop = self._crop_and_resize_eye(image, left_bbox)
                quality_score = self._assess_eye_quality(left_eye_crop)
                
                eye_data['left_eye'] = {
                    'image': left_eye_crop,
                    'bbox': left_bbox,
                    'landmarks': landmarks[self.LEFT_EYE_INDICES],
                    'method': 'mediapipe_landmarks',
                    'quality_score': quality_score
                }
            except Exception as e:
                logger.warning(f"Failed to extract left eye: {e}")
                eye_data['left_eye'] = None
            
            # Right eye (from image perspective, which is subject's left eye)
            try:
                right_bbox = self._get_eye_bbox(
                    landmarks, self.RIGHT_EYE_INDICES, image.shape
                )
                right_eye_crop = self._crop_and_resize_eye(image, right_bbox)
                quality_score = self._assess_eye_quality(right_eye_crop)
                
                eye_data['right_eye'] = {
                    'image': right_eye_crop,
                    'bbox': right_bbox,
                    'landmarks': landmarks[self.RIGHT_EYE_INDICES],
                    'method': 'mediapipe_landmarks',
                    'quality_score': quality_score
                }
            except Exception as e:
                logger.warning(f"Failed to extract right eye: {e}")
                eye_data['right_eye'] = None
            
            # Check if at least one eye was extracted
            if eye_data['left_eye'] is None and eye_data['right_eye'] is None:
                return None
            
            return eye_data
            
        except Exception as e:
            logger.warning(f"MediaPipe landmark extraction failed: {e}")
            return None
    
    def _estimate_eyes_center_based(self, image: np.ndarray) -> Optional[Dict[str, Dict]]:
        """
        Last resort: estimate eye positions based on image center and facial proportions.
        
        Args:
            image: Input image
            
        Returns:
            Estimated eye data or None
        """
        try:
            height, width = image.shape[:2]
            
            # Assume face occupies central 60% of image
            face_width = int(width * 0.6)
            face_height = int(height * 0.7)
            face_x_center = width // 2
            face_y_center = int(height * 0.45)  # Face center slightly above image center
            
            # Eye positions based on facial proportions
            eye_y = face_y_center - int(face_height * 0.1)  # Eyes above face center
            eye_distance = int(face_width * 0.3)  # Distance between eyes
            eye_size = int(min(face_width, face_height) * 0.12)  # Eye region size
            
            # Left eye position
            left_eye_x = face_x_center - eye_distance // 2
            left_bbox = (
                max(0, left_eye_x - eye_size),
                max(0, eye_y - eye_size),
                min(width, left_eye_x + eye_size),
                min(height, eye_y + eye_size)
            )
            
            # Right eye position
            right_eye_x = face_x_center + eye_distance // 2
            right_bbox = (
                max(0, right_eye_x - eye_size),
                max(0, eye_y - eye_size),
                min(width, right_eye_x + eye_size),
                min(height, eye_y + eye_size)
            )
            
            # Extract eye crops
            left_eye_crop = self._crop_and_resize_eye(image, left_bbox)
            right_eye_crop = self._crop_and_resize_eye(image, right_bbox)
            
            # Assess quality
            left_quality = self._assess_eye_quality(left_eye_crop)
            right_quality = self._assess_eye_quality(right_eye_crop)
            
            # Only return if quality is reasonable
            if left_quality < 0.3 and right_quality < 0.3:
                logger.warning("Center-based estimation resulted in poor quality eye crops")
                return None
            
            eye_data = {
                'left_eye': {
                    'image': left_eye_crop,
                    'bbox': left_bbox,
                    'landmarks': None,
                    'method': 'center_based_estimation',
                    'quality_score': left_quality
                },
                'right_eye': {
                    'image': right_eye_crop,
                    'bbox': right_bbox,
                    'landmarks': None,
                    'method': 'center_based_estimation',
                    'quality_score': right_quality
                }
            }
            
            logger.info("Eyes estimated using center-based method")
            return eye_data
            
        except Exception as e:
            logger.error(f"Center-based estimation failed: {e}")
            return None
    
    def _assess_eye_quality(self, eye_image: np.ndarray) -> float:
        """
        Assess the quality of an extracted eye region.
        
        Args:
            eye_image: Eye crop image
            
        Returns:
            Quality score between 0 and 1
        """
        try:
            if eye_image.size == 0:
                return 0.0
            
            # Convert to grayscale for analysis
            gray = cv2.cvtColor(eye_image, cv2.COLOR_RGB2GRAY)
            
            # Calculate various quality metrics
            
            # 1. Contrast (Michelson contrast)
            max_val = np.max(gray)
            min_val = np.min(gray)
            if max_val + min_val > 0:
                contrast = (max_val - min_val) / (max_val + min_val)
            else:
                contrast = 0
            
            # 2. Sharpness (variance of Laplacian)
            laplacian_var = cv2.Laplacian(gray, cv2.CV_64F).var()
            sharpness = min(laplacian_var / 1000.0, 1.0)  # Normalize
            
            # 3. Brightness appropriateness
            mean_brightness = np.mean(gray)
            brightness_score = 1.0 - abs(mean_brightness - 127) / 127.0
            
            # 4. Edge density (indicator of detail)
            edges = cv2.Canny(gray, 50, 150)
            edge_density = np.sum(edges > 0) / edges.size
            
            # Combine metrics
            quality_score = (
                contrast * 0.3 +
                sharpness * 0.3 +
                brightness_score * 0.2 +
                edge_density * 0.2
            )
            
            return min(max(quality_score, 0.0), 1.0)
            
        except Exception as e:
            logger.debug(f"Quality assessment failed: {e}")
            return 0.5  # Default medium quality
    
    def preprocess_eye(self, eye_image: np.ndarray) -> torch.Tensor:
        """
        Preprocess eye image for model inference with advanced techniques.
        
        Args:
            eye_image: Eye crop image (numpy array)
            
        Returns:
            Preprocessed tensor ready for model input
        """
        # Ensure image is uint8
        if eye_image.dtype != np.uint8:
            eye_image = (eye_image * 255).astype(np.uint8)
        
        # Apply preprocessing transform
        tensor = self.preprocess_transform(eye_image)
        
        return tensor
    
    def visualize_eye_detection(
        self,
        image: np.ndarray,
        eye_data: Dict[str, Dict],
        save_path: Optional[str] = None
    ) -> np.ndarray:
        """
        Visualize eye detection results with enhanced information display.
        
        Args:
            image: Original face image
            eye_data: Eye extraction results
            save_path: Optional path to save the visualization
            
        Returns:
            Image with eye bounding boxes and information drawn
        """
        vis_image = image.copy()
        
        # Draw bounding boxes and information
        colors = {
            'left_eye': (0, 255, 0),   # Green
            'right_eye': (0, 0, 255)  # Red
        }
        
        for eye_side, eye_info in eye_data.items():
            if eye_info is not None:
                bbox = eye_info['bbox']
                color = colors[eye_side]
                method = eye_info.get('method', 'unknown')
                quality = eye_info.get('quality_score', 0.0)
                
                # Draw rectangle
                cv2.rectangle(
                    vis_image,
                    (bbox[0], bbox[1]),
                    (bbox[2], bbox[3]),
                    color,
                    2
                )
                
                # Create label with method and quality info
                label = f"{eye_side.replace('_', ' ').title()}"
                quality_label = f"Q: {quality:.2f}"
                method_label = f"M: {method.split('_')[0]}"
                
                # Draw labels
                y_offset = bbox[1] - 40
                cv2.putText(vis_image, label, (bbox[0], y_offset), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
                cv2.putText(vis_image, quality_label, (bbox[0], y_offset + 15), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
                cv2.putText(vis_image, method_label, (bbox[0], y_offset + 30), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
        
        # Save if path provided
        if save_path:
            # Convert to BGR for saving with OpenCV
            bgr_image = cv2.cvtColor(vis_image, cv2.COLOR_RGB2BGR)
            cv2.imwrite(save_path, bgr_image)
            logger.info(f"Visualization saved to: {save_path}")
        
        return vis_image
    
    def batch_extract_eyes(
        self,
        image_paths: list,
        output_dir: str,
        save_crops: bool = True,
        save_visualizations: bool = False
    ) -> Dict:
        """
        Extract eyes from multiple images in batch.
        
        Args:
            image_paths: List of image file paths
            output_dir: Directory to save results
            save_crops: Whether to save individual eye crops
            save_visualizations: Whether to save visualization images
            
        Returns:
            Dictionary with processing results
        """
        import os
        from pathlib import Path
        
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        if save_crops:
            crops_dir = output_path / "eye_crops"
            crops_dir.mkdir(exist_ok=True)
        
        if save_visualizations:
            vis_dir = output_path / "visualizations"
            vis_dir.mkdir(exist_ok=True)
        
        results = {
            'processed': 0,
            'successful': 0,
            'failed': [],
            'eye_counts': {'left_eye': 0, 'right_eye': 0}
        }
        
        for i, image_path in enumerate(image_paths):
            try:
                logger.info(f"Processing {i+1}/{len(image_paths)}: {image_path}")
                
                # Load image
                image = cv2.imread(image_path)
                if image is None:
                    results['failed'].append(f"{image_path}: Could not load image")
                    continue
                
                image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                
                # Extract eyes
                eye_data = self.extract_eyes(image_rgb)
                
                if eye_data is None:
                    results['failed'].append(f"{image_path}: No face detected")
                    continue
                
                # Get base filename
                base_name = Path(image_path).stem
                
                # Save eye crops
                if save_crops:
                    for eye_side, eye_info in eye_data.items():
                        if eye_info is not None:
                            crop_path = crops_dir / f"{base_name}_{eye_side}.jpg"
                            cv2.imwrite(
                                str(crop_path),
                                cv2.cvtColor(eye_info['image'], cv2.COLOR_RGB2BGR)
                            )
                            results['eye_counts'][eye_side] += 1
                
                # Save visualization
                if save_visualizations:
                    vis_image = self.visualize_eye_detection(image_rgb, eye_data)
                    vis_path = vis_dir / f"{base_name}_detection.jpg"
                    cv2.imwrite(
                        str(vis_path),
                        cv2.cvtColor(vis_image, cv2.COLOR_RGB2BGR)
                    )
                
                results['successful'] += 1
                
            except Exception as e:
                results['failed'].append(f"{image_path}: {str(e)}")
            
            finally:
                results['processed'] += 1
        
        logger.info(f"Batch processing completed: {results['successful']}/{results['processed']} successful")
        
        return results


# Export the main class with backward compatibility
EyeCropper = AdvancedEyeCropper  # Alias for backward compatibility
__all__ = ['AdvancedEyeCropper', 'EyeCropper']
