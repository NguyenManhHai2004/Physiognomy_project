#!/usr/bin/env python3
"""
Eyes Analysis Service - Main Inference Script

This script integrates Module 1 (Eye Geometry Analysis) and Module 2 (Eyelid Classification)
to provide a complete eye analysis result for a sample image.

Usage:
    python run_inference.py

Output:
    JSON with 4 key attributes:
    - eye_direction: Direction/orientation of eyes
    - eye_size: Size of the eyes (small/medium/big) based on geometric analysis
    - eye_spacing: Spacing between the eyes
    - eyelid_type: Type of eyelid (single_lid/double_lid)
"""

import os
import sys
import json
import logging
import traceback
from pathlib import Path
from typing import Dict, Any

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Fix paths for proper imports
current_dir = Path(__file__).parent
models_dir = current_dir.parent
sys.path.append(str(models_dir))  # Add models directory to path
sys.path.append(str(current_dir))  # Also add eyes_service directory

# Create direct references to module paths
module1_path = current_dir / "module1_eye_geometry"
module2_path = current_dir / "module2_eyelid_classification"
sys.path.append(str(module1_path))
sys.path.append(str(module2_path))

# Try direct imports first
try:
    # Import module1 components directly
    from module1_eye_geometry.src.inference import EyeGeometryAnalyzer
    module1_available = True
    logger.info("Module 1 direct import successful")
except ImportError as e:
    logger.warning(f"Module 1 direct import failed: {e}")
    module1_available = False

try:
    # Import module2 components directly
    from module2_eyelid_classification.inference import EyelidInference
    module2_available = True
    logger.info("Module 2 direct import successful")
except ImportError as e:
    logger.warning(f"Module 2 direct import failed: {e}")
    module2_available = False

# Import the integrated service from eyesshape.py
from eyesshape import predict_eyesshape, EyesAnalysisService, get_eyes_service

def run_sample_inference(image_path=None):
    """
    Run inference on the sample image and output the results
    """
    # Set path to sample image
    if image_path:
        # Convert relative path to absolute if needed
        if not os.path.isabs(image_path):
            sample_image_path = str(Path(os.getcwd()) / image_path)
        else:
            sample_image_path = image_path
    else:
        sample_image_path = str(current_dir / "data" / "sample" / "12.jpg")
    
    if not os.path.exists(sample_image_path):
        logger.error(f"Sample image not found at: {sample_image_path}")
        return None
    
    logger.info(f"Running inference on sample image: {sample_image_path}")
    
    result = None
    
    # Try the integrated approach first
    try:
        logger.info("Trying integrated eyesshape service...")
        service = get_eyes_service()
        if service and (service.eye_geometry_analyzer is not None or service.eyelid_classifier is not None):
            integrated_result = service.analyze_eyes(sample_image_path)
            # The service now returns eye_size directly
            result = {
                "eye_direction": integrated_result.get("eye_direction"),
                "eye_size": integrated_result.get("eye_size"),  # Use eye_size directly
                "eye_spacing": integrated_result.get("eye_spacing"),
                "eyelid_type": integrated_result.get("eyelid_type")
            }
            logger.info("Integrated eyesshape service returned results")
        else:
            logger.warning("Integrated eyesshape service unavailable or components missing")
    except Exception as e:
        logger.error(f"Error using integrated service: {e}")
        logger.error(traceback.format_exc())
    
    # If integrated approach fails or returns None values, try direct approach
    if result is None or all(v is None for v in result.values()):
        logger.info("Trying direct module integration...")
        result = {}
        
        # Try Module 1 directly
        if module1_available:
            try:
                analyzer = EyeGeometryAnalyzer()
                module1_result = analyzer.analyze_image(sample_image_path)
                result["eye_direction"] = module1_result.get("eye_direction")
                result["eye_size"] = module1_result.get("eye_size")  # Use eye_size directly
                result["eye_spacing"] = module1_result.get("eye_spacing")
                logger.info("Module 1 direct analysis successful")
            except Exception as e:
                logger.error(f"Module 1 direct analysis failed: {e}")
                result["eye_direction"] = None
                result["eye_size"] = None
                result["eye_spacing"] = None
        
        # Try Module 2 directly
        if module2_available:
            try:
                # Look for available checkpoint
                checkpoint_path = module2_path / "checkpoints"
                checkpoint_file = None
                
                if checkpoint_path.exists():
                    checkpoint_files = list(checkpoint_path.glob("*.ckpt"))
                    if checkpoint_files:
                        checkpoint_file = str(checkpoint_files[0])
                
                eyelid_classifier = EyelidInference(model_path=checkpoint_file)
                eyelid_result = eyelid_classifier.predict(sample_image_path)
                
                # Map prediction to standard format
                prediction = eyelid_result.get('prediction', '')
                if prediction == 'single':
                    result["eyelid_type"] = "single_lid"
                elif prediction == 'double':
                    result["eyelid_type"] = "double_lid"
                else:
                    result["eyelid_type"] = None
                    
                logger.info(f"Module 2 direct analysis successful: {prediction}")
            except Exception as e:
                logger.error(f"Module 2 direct analysis failed: {e}")
                result["eyelid_type"] = None
    
    # Clean the result - we only want these 4 attributes
    final_result = {
        "eye_direction": result.get("eye_direction"),
        "eye_size": result.get("eye_size"),  # Size classification: small/medium/big
        "eye_spacing": result.get("eye_spacing"),
        "eyelid_type": result.get("eyelid_type")
    }
    
    # Print results in a formatted way
    print("\n=== Eyes Analysis Results ===")
    print(f"Image: {os.path.basename(sample_image_path)}")
    print("\nResults:")
    print(json.dumps(final_result, indent=2))
    
    # Save results to JSON file
    output_path = current_dir / "data" / "sample" / "results.json"
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(final_result, f, indent=4, ensure_ascii=False)
    
    logger.info(f"Results saved to: {output_path}")
    
    return final_result

if __name__ == "__main__":
    # Run inference on sample image
    print("\nRunning eyes analysis inference...")
    
    # Handle command line arguments
    image_path = None
    if len(sys.argv) > 1:
        image_path = sys.argv[1]
        print(f"Using image: {image_path}")
    
    result = run_sample_inference(image_path)
    
    # Exit with status code
    if result and any(v is not None for v in result.values()):
        print("\nAnalysis completed successfully.")
        sys.exit(0)
    else:
        print("\nAnalysis failed to produce any results.")
        sys.exit(1)
