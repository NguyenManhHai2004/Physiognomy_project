"""
Inference Script for Eyelid Classification

This script handles inference from full face images, extracting eye regions
using MediaPipe and classifying eyelid types using the trained model.
"""

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Dict, Union, Optional
import base64
import io

import torch
import numpy as np
from PIL import Image
import cv2

# Add project root to path
# sys.path.append(str(Path(__file__).parent))

# NOTE: These imports are now handled by dependency injection
# from models.eyelid_classifier import EyelidClassifier
# from utils.eye_cropper import EyeCropper
# from configs.config import Config

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class EyelidInference:
    """
    Inference class for eyelid classification from face images.
    """
    
    def __init__(
        self,
        model_path: str,
        device: str = "auto",
        confidence_threshold: float = 0.5
    ):
        """
        Initialize the inference engine.
        
        Args:
            model_path: Path to the trained model checkpoint
            device: Device to use ('auto', 'cpu', 'cuda')
            confidence_threshold: Confidence threshold for predictions
        """
        self.model_path = model_path
        self.confidence_threshold = confidence_threshold
        
        # Setup device
        if device == "auto":
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)
        
        logger.info(f"Using device: {self.device}")
        
        # Initialize components
        self.config = Config()
        self.model = None
        self.eye_cropper = EyeCropper(
            crop_size=self.config.data.image_size,
            padding_ratio=0.3
        )
        self.class_names = ["single", "double"]
        
        # Load model
        self._load_model()
        
    def _load_model(self):
        """Load the trained model from checkpoint."""
        logger.info(f"Loading model from: {self.model_path}")
        
        try:
            self.model = EyelidClassifier.load_from_checkpoint(
                self.model_path,
                model_config=self.config.model,
                training_config=self.config.training,
                map_location=self.device
            )
            self.model.eval()
            self.model.to(self.device)
            
            logger.info("Model loaded successfully")
            
        except Exception as e:
            logger.error(f"Failed to load model: {e}")
            raise
    
    def _predict_eye(self, eye_image: np.ndarray) -> Dict:
        """
        Predict eyelid type for a single eye image.
        
        Args:
            eye_image: Eye crop image
            
        Returns:
            Dictionary containing prediction results
        """
        # Preprocess eye image
        eye_tensor = self.eye_cropper.preprocess_eye(eye_image)
        eye_tensor = eye_tensor.unsqueeze(0).to(self.device)  # Add batch dimension
        
        # Make prediction
        with torch.no_grad():
            logits = self.model(eye_tensor)
            probability = torch.sigmoid(logits).item()
            prediction = "double" if probability > self.confidence_threshold else "single"
            confidence = max(probability, 1 - probability)
        
        return {
            "prediction": prediction,
            "confidence": float(confidence),
            "probability_double_lid": float(probability),
            "probability_single_lid": float(1 - probability)
        }
    
    def predict_from_face_image(
        self,
        image: Union[str, np.ndarray, Image.Image],
        return_eye_images: bool = True,
        return_visualization: bool = False
    ) -> Dict:
        """
        Predict eyelid types from a full face image.
        
        Args:
            image: Input face image (path, numpy array, or PIL Image)
            return_eye_images: Whether to return base64-encoded eye images
            return_visualization: Whether to return visualization image
            
        Returns:
            Dictionary containing prediction results for both eyes
        """
        logger.info("Starting eyelid prediction from face image")
        
        # Load and convert image
        if isinstance(image, str):
            # Load from file path
            face_image = cv2.imread(image)
            if face_image is None:
                return {"error": f"Could not load image from path: {image}"}
            face_image = cv2.cvtColor(face_image, cv2.COLOR_BGR2RGB)
            
        elif isinstance(image, Image.Image):
            # Convert PIL Image to numpy array
            face_image = np.array(image.convert('RGB'))
            
        elif isinstance(image, np.ndarray):
            # Assume it's already in RGB format
            face_image = image
            
        else:
            return {"error": f"Unsupported image type: {type(image)}"}
        
        # Extract eye regions
        try:
            eye_crops = self.eye_cropper.extract_eyes(face_image)
        except Exception as e:
            logger.error(f"Failed to extract eyes: {e}")
            return {"error": f"Failed to extract eyes: {str(e)}"}
        
        if eye_crops is None:
            return {
                "error": "No eyes detected in the image",
                "left_eye": None,
                "right_eye": None
            }
        
        results = {}
        
        # Process each eye
        for eye_side, eye_data in eye_crops.items():
            if eye_data is None:
                results[eye_side] = {
                    "prediction": "unknown",
                    "confidence": 0.0,
                    "error": "Eye not detected"
                }
                continue
            
            eye_image = eye_data["image"]
            bbox = eye_data["bbox"]
            
            # Make prediction
            try:
                prediction_result = self._predict_eye(eye_image)
                
                # Add bounding box information
                prediction_result["bbox"] = {
                    "x_min": int(bbox[0]),
                    "y_min": int(bbox[1]),
                    "x_max": int(bbox[2]),
                    "y_max": int(bbox[3])
                }
                
                # Add eye image if requested
                if return_eye_images:
                    eye_pil = Image.fromarray(eye_image)
                    eye_buffer = io.BytesIO()
                    eye_pil.save(eye_buffer, format="JPEG", quality=95)
                    eye_base64 = base64.b64encode(eye_buffer.getvalue()).decode()
                    prediction_result["eye_image_base64"] = eye_base64
                
                results[eye_side] = prediction_result
                
            except Exception as e:
                logger.error(f"Failed to predict {eye_side}: {e}")
                results[eye_side] = {
                    "prediction": "unknown",
                    "confidence": 0.0,
                    "error": f"Prediction failed: {str(e)}"
                }
        
        # Add visualization if requested
        if return_visualization and eye_crops:
            try:
                vis_image = self.eye_cropper.visualize_eye_detection(face_image, eye_crops)
                vis_pil = Image.fromarray(vis_image)
                vis_buffer = io.BytesIO()
                vis_pil.save(vis_buffer, format="JPEG", quality=95)
                vis_base64 = base64.b64encode(vis_buffer.getvalue()).decode()
                results["visualization_base64"] = vis_base64
            except Exception as e:
                logger.warning(f"Failed to create visualization: {e}")
        
        # Add summary
        results["summary"] = self._create_summary(results)
        
        logger.info("Eyelid prediction completed")
        return results
    
    def _calculate_overall_eyelid_type(self, results: Dict) -> Dict:
        """
        Calculate overall eyelid type from both eyes using multiple algorithms and metrics.
        
        Args:
            results: Individual eye prediction results
            
        Returns:
            Dictionary containing overall eyelid classification with metrics
        """
        # Extract valid predictions
        left_eye = results.get("left_eye", {})
        right_eye = results.get("right_eye", {})
        
        # Check if both eyes were detected successfully
        left_valid = "error" not in left_eye and left_eye.get("prediction") is not None
        right_valid = "error" not in right_eye and right_eye.get("prediction") is not None
        
        if not left_valid and not right_valid:
            return {
                "eyelid_type": "unknown",
                "confidence": 0.0,
                "method": "no_detection",
                "details": "No eyes detected successfully"
            }
        
        # Algorithm 1: Confidence-Weighted Average
        overall_weighted = self._confidence_weighted_classification(left_eye, right_eye, left_valid, right_valid)
        
        # Algorithm 2: Majority Vote with Confidence
        overall_majority = self._majority_vote_classification(left_eye, right_eye, left_valid, right_valid)
        
        # Algorithm 3: Probability-Based Ensemble
        overall_probability = self._probability_ensemble_classification(left_eye, right_eye, left_valid, right_valid)
        
        # Algorithm 4: Asymmetry-Aware Classification
        overall_asymmetry = self._asymmetry_aware_classification(left_eye, right_eye, left_valid, right_valid)
        
        # Select the best method based on confidence and consensus
        final_result = self._select_best_classification([
            overall_weighted, overall_majority, overall_probability, overall_asymmetry
        ])
        
        return final_result
    
    def _confidence_weighted_classification(self, left_eye: Dict, right_eye: Dict, left_valid: bool, right_valid: bool) -> Dict:
        """Classification based on confidence-weighted average of probabilities."""
        if not left_valid and not right_valid:
            return {"eyelid_type": "unknown", "confidence": 0.0, "method": "confidence_weighted", "details": "No valid eyes"}
        
        total_weight = 0.0
        weighted_prob_double = 0.0
        
        if left_valid:
            left_conf = left_eye.get("confidence", 0.0)
            left_prob = left_eye.get("probability_double_lid", 0.0)
            weighted_prob_double += left_conf * left_prob
            total_weight += left_conf
        
        if right_valid:
            right_conf = right_eye.get("confidence", 0.0)
            right_prob = right_eye.get("probability_double_lid", 0.0)
            weighted_prob_double += right_conf * right_prob
            total_weight += right_conf
        
        if total_weight == 0:
            return {"eyelid_type": "unknown", "confidence": 0.0, "method": "confidence_weighted", "details": "Zero total weight"}
        
        final_prob_double = weighted_prob_double / total_weight
        final_prediction = "double" if final_prob_double > self.confidence_threshold else "single"
        final_confidence = max(final_prob_double, 1 - final_prob_double)
        
        return {
            "eyelid_type": final_prediction,
            "confidence": float(final_confidence),
            "probability_double": float(final_prob_double),
            "method": "confidence_weighted",
            "details": f"Weighted average of {int(left_valid) + int(right_valid)} eyes"
        }
    
    def _majority_vote_classification(self, left_eye: Dict, right_eye: Dict, left_valid: bool, right_valid: bool) -> Dict:
        """Classification based on majority vote with confidence tie-breaking."""
        if not left_valid and not right_valid:
            return {"eyelid_type": "unknown", "confidence": 0.0, "method": "majority_vote", "details": "No valid eyes"}
        
        predictions = []
        confidences = []
        probs_double = []
        
        if left_valid:
            predictions.append(left_eye.get("prediction", "unknown"))
            confidences.append(left_eye.get("confidence", 0.0))
            probs_double.append(left_eye.get("probability_double_lid", 0.0))
        
        if right_valid:
            predictions.append(right_eye.get("prediction", "unknown"))
            confidences.append(right_eye.get("confidence", 0.0))
            probs_double.append(right_eye.get("probability_double_lid", 0.0))
        
        # Single eye case
        if len(predictions) == 1:
            return {
                "eyelid_type": predictions[0],
                "confidence": float(confidences[0]),
                "probability_double": float(probs_double[0]),
                "method": "majority_vote",
                "details": "Single eye detection"
            }
        
        # Both eyes case
        if predictions[0] == predictions[1]:
            # Consistent predictions - use average confidence
            avg_confidence = np.mean(confidences)
            avg_prob_double = np.mean(probs_double)
            return {
                "eyelid_type": predictions[0],
                "confidence": float(avg_confidence),
                "probability_double": float(avg_prob_double),
                "method": "majority_vote",
                "details": "Consistent predictions from both eyes"
            }
        else:
            # Conflicting predictions - use higher confidence
            max_conf_idx = np.argmax(confidences)
            return {
                "eyelid_type": predictions[max_conf_idx],
                "confidence": float(confidences[max_conf_idx]),
                "probability_double": float(probs_double[max_conf_idx]),
                "method": "majority_vote",
                "details": f"Conflict resolved by higher confidence ({confidences[max_conf_idx]:.3f} vs {confidences[1-max_conf_idx]:.3f})"
            }
    
    def _probability_ensemble_classification(self, left_eye: Dict, right_eye: Dict, left_valid: bool, right_valid: bool) -> Dict:
        """Classification based on geometric mean of probabilities."""
        if not left_valid and not right_valid:
            return {"eyelid_type": "unknown", "confidence": 0.0, "method": "probability_ensemble", "details": "No valid eyes"}
        
        probs_double = []
        confidences = []
        
        if left_valid:
            probs_double.append(left_eye.get("probability_double_lid", 0.0))
            confidences.append(left_eye.get("confidence", 0.0))
        
        if right_valid:
            probs_double.append(right_eye.get("probability_double_lid", 0.0))
            confidences.append(right_eye.get("confidence", 0.0))
        
        # Use geometric mean for probabilities (more conservative)
        ensemble_prob_double = float(np.power(np.prod(probs_double), 1.0 / len(probs_double)))
        ensemble_confidence = float(np.mean(confidences))
        
        final_prediction = "double" if ensemble_prob_double > self.confidence_threshold else "single"
        final_confidence = max(ensemble_prob_double, 1 - ensemble_prob_double)
        
        return {
            "eyelid_type": final_prediction,
            "confidence": float(final_confidence),
            "probability_double": ensemble_prob_double,
            "method": "probability_ensemble",
            "details": f"Geometric mean of {len(probs_double)} eye probabilities"
        }
    
    def _asymmetry_aware_classification(self, left_eye: Dict, right_eye: Dict, left_valid: bool, right_valid: bool) -> Dict:
        """Classification that considers natural eye asymmetry."""
        if not left_valid and not right_valid:
            return {"eyelid_type": "unknown", "confidence": 0.0, "method": "asymmetry_aware", "details": "No valid eyes"}
        
        if not (left_valid and right_valid):
            # Single eye - use direct result
            valid_eye = left_eye if left_valid else right_eye
            return {
                "eyelid_type": valid_eye.get("prediction", "unknown"),
                "confidence": float(valid_eye.get("confidence", 0.0)),
                "probability_double": float(valid_eye.get("probability_double_lid", 0.0)),
                "method": "asymmetry_aware",
                "details": "Single eye detection"
            }
        
        # Both eyes available - consider asymmetry
        left_prob = left_eye.get("probability_double_lid", 0.0)
        right_prob = right_eye.get("probability_double_lid", 0.0)
        left_conf = left_eye.get("confidence", 0.0)
        right_conf = right_eye.get("confidence", 0.0)
        
        # Calculate asymmetry penalty
        prob_diff = abs(left_prob - right_prob)
        asymmetry_penalty = min(prob_diff * 0.5, 0.2)  # Max 20% penalty
        
        # Weighted average with asymmetry consideration
        total_weight = left_conf + right_conf
        if total_weight > 0:
            weighted_prob = (left_conf * left_prob + right_conf * right_prob) / total_weight
        else:
            weighted_prob = (left_prob + right_prob) / 2
        
        # Apply asymmetry penalty to confidence
        base_confidence = max(weighted_prob, 1 - weighted_prob)
        adjusted_confidence = base_confidence * (1 - asymmetry_penalty)
        
        final_prediction = "double" if weighted_prob > self.confidence_threshold else "single"
        
        return {
            "eyelid_type": final_prediction,
            "confidence": float(adjusted_confidence),
            "probability_double": float(weighted_prob),
            "method": "asymmetry_aware",
            "details": f"Asymmetry penalty: {asymmetry_penalty:.3f}, prob diff: {prob_diff:.3f}"
        }
    
    def _select_best_classification(self, classifications: list) -> Dict:
        """Select the best classification method based on confidence and consensus."""
        # Filter out unknown classifications
        valid_classifications = [c for c in classifications if c["eyelid_type"] != "unknown"]
        
        if not valid_classifications:
            return classifications[0]  # Return first (likely all unknown)
        
        # Count votes for each prediction
        votes = {}
        for c in valid_classifications:
            pred = c["eyelid_type"]
            if pred not in votes:
                votes[pred] = {"count": 0, "total_confidence": 0.0, "methods": []}
            votes[pred]["count"] += 1
            votes[pred]["total_confidence"] += c["confidence"]
            votes[pred]["methods"].append(c["method"])
        
        # Find consensus or highest confidence
        best_pred = None
        best_score = 0.0
        
        for pred, data in votes.items():
            # Score = vote_ratio * average_confidence
            vote_ratio = data["count"] / len(valid_classifications)
            avg_confidence = data["total_confidence"] / data["count"]
            score = vote_ratio * avg_confidence
            
            if score > best_score:
                best_score = score
                best_pred = pred
        
        # Find the classification with best prediction and highest confidence
        best_classification = None
        best_confidence = 0.0
        
        for c in valid_classifications:
            if c["eyelid_type"] == best_pred and c["confidence"] > best_confidence:
                best_confidence = c["confidence"]
                best_classification = c
        
        # Add consensus information
        if best_classification:
            consensus_info = votes[best_pred]
            best_classification["consensus"] = {
                "vote_count": consensus_info["count"],
                "total_methods": len(valid_classifications),
                "supporting_methods": consensus_info["methods"],
                "consensus_score": float(best_score)
            }
        
        return best_classification or valid_classifications[0]
    
    def _create_summary(self, results: Dict) -> Dict:
        """Create a comprehensive summary of the prediction results."""
        # Calculate overall eyelid type
        overall_result = self._calculate_overall_eyelid_type(results)
        
        # Basic summary information
        summary = {
            "both_eyes_detected": True,
            "individual_predictions": {},
            "overall_eyelid_type": overall_result.get("eyelid_type", "unknown"),
            "overall_confidence": overall_result.get("confidence", 0.0),
            "classification_method": overall_result.get("method", "unknown"),
            "classification_details": overall_result.get("details", ""),
        }
        
        # Add consensus information if available
        if "consensus" in overall_result:
            summary["consensus_info"] = overall_result["consensus"]
        
        # Individual eye information
        valid_predictions = []
        confidences = []
        
        for eye_side in ["left_eye", "right_eye"]:
            if eye_side in results and "error" not in results[eye_side]:
                prediction = results[eye_side]["prediction"]
                confidence = results[eye_side]["confidence"]
                
                summary["individual_predictions"][eye_side] = {
                    "prediction": prediction,
                    "confidence": confidence,
                    "probability_double": results[eye_side].get("probability_double_lid", 0.0)
                }
                valid_predictions.append(prediction)
                confidences.append(confidence)
            else:
                summary["both_eyes_detected"] = False
                error_msg = results.get(eye_side, {}).get("error", "Unknown error")
                summary["individual_predictions"][eye_side] = {
                    "error": error_msg
                }
        
        # Additional metrics
        if confidences:
            summary["average_individual_confidence"] = float(np.mean(confidences))
            summary["confidence_std"] = float(np.std(confidences)) if len(confidences) > 1 else 0.0
        
        if len(valid_predictions) == 2:
            summary["eyes_consistent"] = valid_predictions[0] == valid_predictions[1]
            summary["asymmetry_detected"] = not summary["eyes_consistent"]
        else:
            summary["eyes_consistent"] = None
            summary["asymmetry_detected"] = None
        
        # Quality indicators
        summary["prediction_quality"] = self._assess_prediction_quality(summary, overall_result)
        
        return summary
    
    def _assess_prediction_quality(self, summary: Dict, overall_result: Dict) -> Dict:
        """Assess the quality of the prediction based on multiple factors."""
        quality_score = 0.0
        quality_factors = []
        
        # Factor 1: Both eyes detected (weight: 0.3)
        if summary["both_eyes_detected"]:
            quality_score += 0.3
            quality_factors.append("both_eyes_detected")
        else:
            quality_score += 0.1  # Partial credit for single eye
        
        # Factor 2: High confidence (weight: 0.3)
        confidence = overall_result.get("confidence", 0.0)
        if confidence >= 0.8:
            quality_score += 0.3
            quality_factors.append("high_confidence")
        elif confidence >= 0.6:
            quality_score += 0.2
            quality_factors.append("medium_confidence")
        elif confidence >= 0.5:
            quality_score += 0.1
            quality_factors.append("low_confidence")
        
        # Factor 3: Eyes consistency (weight: 0.2)
        if summary.get("eyes_consistent") is True:
            quality_score += 0.2
            quality_factors.append("eyes_consistent")
        elif summary.get("eyes_consistent") is False:
            # Asymmetry might be natural, so partial credit
            quality_score += 0.1
            quality_factors.append("asymmetric_but_detected")
        
        # Factor 4: Method consensus (weight: 0.2)
        consensus_info = overall_result.get("consensus", {})
        consensus_score = consensus_info.get("consensus_score", 0.0)
        if consensus_score >= 0.8:
            quality_score += 0.2
            quality_factors.append("high_consensus")
        elif consensus_score >= 0.6:
            quality_score += 0.15
            quality_factors.append("medium_consensus")
        elif consensus_score >= 0.4:
            quality_score += 0.1
            quality_factors.append("low_consensus")
        
        # Determine quality level
        if quality_score >= 0.8:
            quality_level = "excellent"
        elif quality_score >= 0.7:
            quality_level = "good"
        elif quality_score >= 0.5:
            quality_level = "fair"
        else:
            quality_level = "poor"
        
        return {
            "score": float(min(quality_score, 1.0)),
            "level": quality_level,
            "factors": quality_factors,
            "confidence_score": float(confidence),
            "consensus_score": float(consensus_score)
        }
    
    def predict_batch(
        self,
        image_paths: list,
        output_dir: str,
        save_results: bool = True,
        save_visualizations: bool = False
    ) -> Dict:
        """
        Predict eyelid types for multiple images.
        
        Args:
            image_paths: List of image file paths
            output_dir: Directory to save results
            save_results: Whether to save individual results
            save_visualizations: Whether to save visualization images
            
        Returns:
            Dictionary with batch processing results
        """
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        batch_results = {
            "processed": 0,
            "successful": 0,
            "failed": [],
            "results": []
        }
        
        for i, image_path in enumerate(image_paths):
            try:
                logger.info(f"Processing {i+1}/{len(image_paths)}: {image_path}")
                
                # Make prediction
                result = self.predict_from_face_image(
                    image_path,
                    return_eye_images=save_results,
                    return_visualization=save_visualizations
                )
                
                # Add image path to result
                result["image_path"] = image_path
                batch_results["results"].append(result)
                
                # Save individual result if requested
                if save_results:
                    base_name = Path(image_path).stem
                    result_path = output_path / f"{base_name}_result.json"
                    
                    with open(result_path, "w") as f:
                        json.dump(result, f, indent=2)
                
                # Save visualization if requested and available
                if save_visualizations and "visualization_base64" in result:
                    base_name = Path(image_path).stem
                    vis_path = output_path / f"{base_name}_visualization.jpg"
                    
                    # Decode and save visualization
                    vis_data = base64.b64decode(result["visualization_base64"])
                    with open(vis_path, "wb") as f:
                        f.write(vis_data)
                
                if "error" not in result:
                    batch_results["successful"] += 1
                else:
                    batch_results["failed"].append(f"{image_path}: {result['error']}")
                
            except Exception as e:
                error_msg = f"{image_path}: {str(e)}"
                batch_results["failed"].append(error_msg)
                logger.error(f"Failed to process {image_path}: {e}")
            
            finally:
                batch_results["processed"] += 1
        
        # Save batch summary
        summary_path = output_path / "batch_summary.json"
        with open(summary_path, "w") as f:
            json.dump(batch_results, f, indent=2)
        
        logger.info(f"Batch processing completed: {batch_results['successful']}/{batch_results['processed']} successful")
        
        return batch_results

    def get_overall_eyelid_classification(
        self,
        image: Union[str, np.ndarray, Image.Image],
        include_details: bool = False
    ) -> Dict:
        """
        Get overall eyelid classification for a face image in a clean JSON format.
        
        Args:
            image: Input face image (path, numpy array, or PIL Image)
            include_details: Whether to include detailed breakdown
            
        Returns:
            Clean JSON with overall eyelid type classification
        """
        # Get full prediction results
        full_results = self.predict_from_face_image(
            image, 
            return_eye_images=False, 
            return_visualization=False
        )
        
        # Extract summary
        summary = full_results.get("summary", {})
        
        # Create clean result
        clean_result = {
            "eyelid_type": summary.get("overall_eyelid_type", "unknown"),
            "confidence": round(summary.get("overall_confidence", 0.0), 3),
            "quality": summary.get("prediction_quality", {}).get("level", "unknown")
        }
        
        # Add details if requested
        if include_details:
            clean_result.update({
                "method": summary.get("classification_method", "unknown"),
                "both_eyes_detected": summary.get("both_eyes_detected", False),
                "eyes_consistent": summary.get("eyes_consistent"),
                "individual_eyes": summary.get("individual_predictions", {}),
                "quality_score": round(summary.get("prediction_quality", {}).get("score", 0.0), 3)
            })
            
            # Add consensus info if available
            if "consensus_info" in summary:
                clean_result["consensus"] = summary["consensus_info"]
        
        return clean_result
    

def main():
    """Main inference function with CLI arguments."""
    parser = argparse.ArgumentParser(description="Eyelid Classification Inference")
    
    parser.add_argument("--model-path", type=str, required=True,
                       help="Path to the trained model checkpoint")
    parser.add_argument("--image-path", type=str,
                       help="Path to a single image for inference")
    parser.add_argument("--image-dir", type=str,
                       help="Directory containing images for batch inference")
    parser.add_argument("--output-dir", type=str, default="inference_results",
                       help="Directory to save inference results")
    parser.add_argument("--confidence-threshold", type=float, default=0.5,
                       help="Confidence threshold for predictions")
    parser.add_argument("--device", type=str, default="auto",
                       choices=["auto", "cpu", "cuda"],
                       help="Device to use for inference")
    parser.add_argument("--save-visualizations", action="store_true",
                       help="Save visualization images")
    parser.add_argument("--return-eye-images", action="store_true",
                       help="Include eye images in results")
    parser.add_argument("--overall-only", action="store_true",
                       help="Return only overall eyelid classification")
    parser.add_argument("--include-details", action="store_true",
                       help="Include detailed breakdown in overall classification")
    
    args = parser.parse_args()
    
    if not args.image_path and not args.image_dir:
        parser.error("Either --image-path or --image-dir must be specified")
    
    # Initialize inference engine
    try:
        inference_engine = EyelidInference(
            model_path=args.model_path,
            device=args.device,
            confidence_threshold=args.confidence_threshold
        )
        
        if args.image_path:
            # Single image inference
            logger.info(f"Running inference on single image: {args.image_path}")
            
            if args.overall_only:
                # Get only overall classification
                result = inference_engine.get_overall_eyelid_classification(
                    args.image_path,
                    include_details=args.include_details
                )
            else:
                # Get full results
                result = inference_engine.predict_from_face_image(
                    args.image_path,
                    return_eye_images=args.return_eye_images,
                    return_visualization=args.save_visualizations
                )
            
            # Print results
            print("\n" + "="*60)
            if args.overall_only:
                print("OVERALL EYELID CLASSIFICATION")
            else:
                print("DETAILED INFERENCE RESULTS")
            print("="*60)
            print(json.dumps(result, indent=2))
            
            # Save results
            output_path = Path(args.output_dir)
            output_path.mkdir(parents=True, exist_ok=True)
            
            filename = "overall_result.json" if args.overall_only else "inference_result.json"
            with open(output_path / filename, "w") as f:
                json.dump(result, f, indent=2)
            
            print(f"\n✅ Results saved to: {output_path / filename}")
            
        elif args.image_dir:
            # Batch inference
            image_dir = Path(args.image_dir)
            if not image_dir.exists():
                raise FileNotFoundError(f"Image directory not found: {image_dir}")
            
            # Get all image files
            image_extensions = ['.jpg', '.jpeg', '.png', '.bmp', '.tiff']
            image_paths = []
            
            for ext in image_extensions:
                image_paths.extend(list(image_dir.glob(f"*{ext}")))
                image_paths.extend(list(image_dir.glob(f"*{ext.upper()}")))
            
            if not image_paths:
                raise ValueError(f"No image files found in {image_dir}")
            
            logger.info(f"Running batch inference on {len(image_paths)} images")
            
            batch_results = inference_engine.predict_batch(
                image_paths=[str(p) for p in image_paths],
                output_dir=args.output_dir,
                save_results=True,
                save_visualizations=args.save_visualizations
            )
            
            print("\n" + "="*60)
            print("BATCH INFERENCE RESULTS")
            print("="*60)
            print(f"Processed: {batch_results['processed']}")
            print(f"Successful: {batch_results['successful']}")
            print(f"Failed: {len(batch_results['failed'])}")
            
            if batch_results['failed']:
                print("\nFailed images:")
                for failed in batch_results['failed']:
                    print(f"  - {failed}")
            
            print(f"\n✅ Results saved to: {args.output_dir}")
            
    except Exception as e:
        logger.error(f"Inference failed: {e}")
        raise


if __name__ == "__main__":
    main()
