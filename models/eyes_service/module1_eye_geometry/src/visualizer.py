"""
Visualization tools for eye geometry analysis debugging and demonstration.

Provides utilities for visualizing landmarks, analysis results, and creating
demonstration materials.
"""

import numpy as np
import cv2
import matplotlib.pyplot as plt
from typing import Dict, Optional, Tuple, List
import logging
from pathlib import Path


class EyeGeometryVisualizer:
    """
    Visualization tools for eye geometry analysis.
    
    Provides methods for creating debug visualizations, analysis demonstrations,
    and result presentations.
    """
    
    def __init__(self):
        """Initialize the visualizer."""
        self.logger = logging.getLogger(__name__)
        
        # Color scheme for visualizations
        self.colors = {
            "face_landmarks": (0, 255, 0),      # Green
            "left_eye": (255, 0, 0),           # Blue
            "right_eye": (0, 0, 255),          # Red
            "text": (255, 255, 255),           # White
            "background": (0, 0, 0),           # Black
            "confidence_high": (0, 255, 0),    # Green
            "confidence_medium": (255, 255, 0), # Yellow
            "confidence_low": (0, 0, 255)      # Red
        }
    
    def create_landmark_visualization(self, image: np.ndarray,
                                    face_landmarks: Optional[np.ndarray] = None,
                                    left_eye_landmarks: Optional[np.ndarray] = None,
                                    right_eye_landmarks: Optional[np.ndarray] = None,
                                    show_connections: bool = True) -> np.ndarray:
        """
        Create comprehensive landmark visualization.
        
        Args:
            image: Original image
            face_landmarks: Face landmarks to visualize
            left_eye_landmarks: Left eye landmarks
            right_eye_landmarks: Right eye landmarks
            show_connections: Whether to draw connections between landmarks
            
        Returns:
            Visualization image
        """
        try:
            vis_image = image.copy()
            
            # Draw face landmarks (small points)
            if face_landmarks is not None:
                for point in face_landmarks:
                    cv2.circle(vis_image, (int(point[0]), int(point[1])), 
                              1, self.colors["face_landmarks"], -1)
            
            # Draw eye landmarks with connections
            if left_eye_landmarks is not None:
                self._draw_eye_landmarks(vis_image, left_eye_landmarks, 
                                       self.colors["left_eye"], show_connections)
            
            if right_eye_landmarks is not None:
                self._draw_eye_landmarks(vis_image, right_eye_landmarks, 
                                       self.colors["right_eye"], show_connections)
            
            return vis_image
            
        except Exception as e:
            self.logger.error(f"Landmark visualization failed: {e}")
            return image
    
    def _draw_eye_landmarks(self, image: np.ndarray, eye_landmarks: np.ndarray, 
                           color: Tuple[int, int, int], show_connections: bool):
        """
        Draw eye landmarks with optional connections.
        
        Args:
            image: Image to draw on
            eye_landmarks: Eye landmark coordinates
            color: Color for drawing
            show_connections: Whether to draw connections
        """
        # Draw landmark points
        for point in eye_landmarks:
            cv2.circle(image, (int(point[0]), int(point[1])), 2, color, -1)
        
        # Draw connections if requested
        if show_connections and len(eye_landmarks) > 3:
            # Create eye contour by connecting landmarks in order
            points = eye_landmarks.astype(np.int32)
            cv2.polylines(image, [points], True, color, 1)
    
    def create_analysis_visualization(self, image: np.ndarray,
                                    analysis_result: Dict[str, any],
                                    landmarks: Optional[Dict[str, np.ndarray]] = None) -> np.ndarray:
        """
        Create comprehensive analysis visualization with results.
        
        Args:
            image: Original image
            analysis_result: Analysis results dictionary
            landmarks: Optional landmarks for overlay
            
        Returns:
            Analysis visualization image
        """
        try:
            # Start with landmark visualization if available
            if landmarks:
                vis_image = self.create_landmark_visualization(
                    image, 
                    landmarks.get("face"),
                    landmarks.get("left_eye"),
                    landmarks.get("right_eye")
                )
            else:
                vis_image = image.copy()
            
            # Add analysis results overlay
            vis_image = self._add_analysis_overlay(vis_image, analysis_result)
            
            # Add confidence visualization
            vis_image = self._add_confidence_bars(vis_image, analysis_result)
            
            return vis_image
            
        except Exception as e:
            self.logger.error(f"Analysis visualization failed: {e}")
            return image
    
    def _add_analysis_overlay(self, image: np.ndarray, analysis_result: Dict[str, any]) -> np.ndarray:
        """
        Add analysis results as text overlay.
        
        Args:
            image: Image to overlay on
            analysis_result: Analysis results
            
        Returns:
            Image with text overlay
        """
        try:
            overlay_image = image.copy()
            
            # Text properties
            font = cv2.FONT_HERSHEY_SIMPLEX
            font_scale = 0.7
            thickness = 2
            
            # Get image dimensions
            height, width = image.shape[:2]
            
            # Prepare result text
            results = [
                f"Eye Shape: {analysis_result.get('eye_shape', 'unknown')}",
                f"Eye Direction: {analysis_result.get('eye_direction', 'unknown')}",
                f"Eye Spacing: {analysis_result.get('eye_spacing', 'unknown')}"
            ]
            
            # Add confidence if available
            if "confidence_scores" in analysis_result:
                overall_conf = analysis_result["confidence_scores"].get("overall", 0)
                results.append(f"Overall Confidence: {overall_conf:.2f}")
            
            # Calculate text positioning
            max_text_width = max(cv2.getTextSize(text, font, font_scale, thickness)[0][0] 
                               for text in results)
            
            # Position overlay (top-left corner with margin)
            x_start = 20
            y_start = 40
            line_height = 35
            
            # Draw background rectangle
            bg_height = len(results) * line_height + 20
            bg_width = max_text_width + 40
            
            cv2.rectangle(overlay_image, (x_start - 10, y_start - 30), 
                         (x_start + bg_width, y_start + bg_height - 30), 
                         self.colors["background"], -1)
            
            # Draw text
            for i, text in enumerate(results):
                y_pos = y_start + i * line_height
                cv2.putText(overlay_image, text, (x_start, y_pos), 
                           font, font_scale, self.colors["text"], thickness)
            
            return overlay_image
            
        except Exception as e:
            self.logger.warning(f"Analysis overlay failed: {e}")
            return image
    
    def _add_confidence_bars(self, image: np.ndarray, analysis_result: Dict[str, any]) -> np.ndarray:
        """
        Add confidence score visualization as bars.
        
        Args:
            image: Image to add bars to
            analysis_result: Analysis results with confidence scores
            
        Returns:
            Image with confidence bars
        """
        try:
            if "confidence_scores" not in analysis_result:
                return image
                
            confidence_image = image.copy()
            confidence_scores = analysis_result["confidence_scores"]
            
            # Bar properties
            bar_width = 200
            bar_height = 20
            bar_spacing = 25
            start_x = 20
            start_y = image.shape[0] - 150  # Bottom area
            
            # Confidence categories
            categories = [
                ("Shape", confidence_scores.get("eye_shape", 0)),
                ("Direction", confidence_scores.get("eye_direction", 0)),
                ("Spacing", confidence_scores.get("eye_spacing", 0)),
                ("Overall", confidence_scores.get("overall", 0))
            ]
            
            # Draw background for bars
            bg_height = len(categories) * bar_spacing + 20
            cv2.rectangle(confidence_image, (start_x - 10, start_y - 10),
                         (start_x + bar_width + 100, start_y + bg_height),
                         self.colors["background"], -1)
            
            # Draw confidence bars
            for i, (category, confidence) in enumerate(categories):
                y_pos = start_y + i * bar_spacing
                
                # Draw bar background
                cv2.rectangle(confidence_image, (start_x + 80, y_pos),
                             (start_x + 80 + bar_width, y_pos + bar_height),
                             (50, 50, 50), -1)
                
                # Draw confidence bar
                bar_fill_width = int(bar_width * confidence)
                bar_color = self._get_confidence_color(confidence)
                
                cv2.rectangle(confidence_image, (start_x + 80, y_pos),
                             (start_x + 80 + bar_fill_width, y_pos + bar_height),
                             bar_color, -1)
                
                # Draw category label
                cv2.putText(confidence_image, category, (start_x, y_pos + 15),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, self.colors["text"], 1)
                
                # Draw confidence value
                conf_text = f"{confidence:.2f}"
                cv2.putText(confidence_image, conf_text, 
                           (start_x + 85 + bar_width, y_pos + 15),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, self.colors["text"], 1)
            
            return confidence_image
            
        except Exception as e:
            self.logger.warning(f"Confidence bars failed: {e}")
            return image
    
    def _get_confidence_color(self, confidence: float) -> Tuple[int, int, int]:
        """
        Get color based on confidence level.
        
        Args:
            confidence: Confidence score (0-1)
            
        Returns:
            BGR color tuple
        """
        if confidence >= 0.8:
            return self.colors["confidence_high"]
        elif confidence >= 0.5:
            return self.colors["confidence_medium"]
        else:
            return self.colors["confidence_low"]
    
    def create_comparison_visualization(self, images: List[np.ndarray],
                                      results: List[Dict[str, any]],
                                      titles: Optional[List[str]] = None) -> np.ndarray:
        """
        Create side-by-side comparison visualization.
        
        Args:
            images: List of images to compare
            results: List of analysis results
            titles: Optional titles for each image
            
        Returns:
            Comparison visualization image
        """
        try:
            if len(images) != len(results):
                raise ValueError("Number of images and results must match")
            
            # Resize images to same height
            target_height = 400
            resized_images = []
            
            for img in images:
                height, width = img.shape[:2]
                aspect_ratio = width / height
                new_width = int(target_height * aspect_ratio)
                resized = cv2.resize(img, (new_width, target_height))
                resized_images.append(resized)
            
            # Create visualizations for each image
            vis_images = []
            for img, result in zip(resized_images, results):
                vis_img = self.create_analysis_visualization(img, result)
                vis_images.append(vis_img)
            
            # Combine horizontally
            combined = np.hstack(vis_images)
            
            # Add titles if provided
            if titles:
                combined = self._add_comparison_titles(combined, titles, len(vis_images))
            
            return combined
            
        except Exception as e:
            self.logger.error(f"Comparison visualization failed: {e}")
            return np.zeros((400, 800, 3), dtype=np.uint8)
    
    def _add_comparison_titles(self, image: np.ndarray, titles: List[str], num_images: int) -> np.ndarray:
        """
        Add titles to comparison visualization.
        
        Args:
            image: Combined comparison image
            titles: List of titles
            num_images: Number of images in comparison
            
        Returns:
            Image with titles
        """
        try:
            # Add title area at top
            title_height = 50
            height, width = image.shape[:2]
            
            # Create new image with title area
            titled_image = np.zeros((height + title_height, width, 3), dtype=np.uint8)
            titled_image[title_height:] = image
            
            # Calculate title positions
            image_width = width // num_images
            
            for i, title in enumerate(titles[:num_images]):
                x_center = (i * image_width) + (image_width // 2)
                
                # Get text size for centering
                (text_width, text_height), _ = cv2.getTextSize(
                    title, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2
                )
                
                x_pos = x_center - (text_width // 2)
                y_pos = title_height // 2 + (text_height // 2)
                
                cv2.putText(titled_image, title, (x_pos, y_pos),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, self.colors["text"], 2)
            
            return titled_image
            
        except Exception as e:
            self.logger.warning(f"Title addition failed: {e}")
            return image
    
    def save_visualization(self, image: np.ndarray, output_path: str) -> bool:
        """
        Save visualization to file.
        
        Args:
            image: Visualization image
            output_path: Output file path
            
        Returns:
            True if successful, False otherwise
        """
        try:
            Path(output_path).parent.mkdir(parents=True, exist_ok=True)
            success = cv2.imwrite(output_path, image)
            
            if success:
                self.logger.info(f"Visualization saved to: {output_path}")
            else:
                self.logger.error(f"Failed to save visualization to: {output_path}")
                
            return success
            
        except Exception as e:
            self.logger.error(f"Visualization save failed: {e}")
            return False


# Convenience functions
def visualize_landmarks(image: np.ndarray, landmarks: Dict[str, np.ndarray], 
                       save_path: Optional[str] = None) -> np.ndarray:
    """
    Convenience function for landmark visualization.
    
    Args:
        image: Original image
        landmarks: Dictionary of landmarks
        save_path: Optional save path
        
    Returns:
        Visualization image
    """
    visualizer = EyeGeometryVisualizer()
    vis_image = visualizer.create_landmark_visualization(
        image,
        landmarks.get("face"),
        landmarks.get("left_eye"),
        landmarks.get("right_eye")
    )
    
    if save_path:
        visualizer.save_visualization(vis_image, save_path)
    
    return vis_image


def visualize_analysis(image: np.ndarray, analysis_result: Dict[str, any],
                      landmarks: Optional[Dict[str, np.ndarray]] = None,
                      save_path: Optional[str] = None) -> np.ndarray:
    """
    Convenience function for analysis visualization.
    
    Args:
        image: Original image
        analysis_result: Analysis results
        landmarks: Optional landmarks
        save_path: Optional save path
        
    Returns:
        Visualization image
    """
    visualizer = EyeGeometryVisualizer()
    vis_image = visualizer.create_analysis_visualization(
        image, analysis_result, landmarks
    )
    
    if save_path:
        visualizer.save_visualization(vis_image, save_path)
    
    return vis_image
