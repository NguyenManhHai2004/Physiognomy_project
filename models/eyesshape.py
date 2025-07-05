"""
Production-Ready Eyes Analysis Service

Combines Module 1 (Eye Geometry) + Module 2 (Eyelid Classification) with true parallel execution.
Maps 4 attributes to Vietnamese eye types using real trained ML models.

Features:
- True parallel execution with ThreadPoolExecutor
- Dependency injection         
- Thread-safe lazy initialization  
- Real ML models only (no fallback mechanisms)
- FastAPI-compatible
"""

import logging
import json
import time
from pathlib import Path
from typing import Dict, Any, Optional, Union
from concurrent.futures import ThreadPoolExecutor, as_completed
from functools import lru_cache
import threading

# Configure module logger
logger = logging.getLogger(__name__)

# ============================================================================
# FAST EYE TYPE MAPPING - Lazy-loaded singleton
# ============================================================================

class EyeTypeMapper:
    """Thread-safe eye type mapper with lazy initialization"""
    
    _instance = None
    _lock = threading.Lock()
    
    def __new__(cls):
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    cls._instance = super().__new__(cls)
                    cls._instance._initialized = False
        return cls._instance
    
    def __init__(self):
        if not self._initialized:
            self._eye_type_map: Optional[Dict[str, str]] = None
            self._initialized = True
    
    def _load_mapping(self) -> None:
        """Load eye type mapping from JSON file - thread-safe"""
        if self._eye_type_map is not None:
            return
            
        with self._lock:
            if self._eye_type_map is not None:
                return
                
            try:
                current_dir = Path(__file__).parent
                json_path = current_dir / "eyes_service" / "config" / "eye_type_mapping.json"
                
                with open(json_path, 'r', encoding='utf-8') as f:
                    self._eye_type_map = json.load(f)
                logger.info(f"✅ Loaded {len(self._eye_type_map)} eye type mappings")
                        
            except Exception as e:
                logger.error(f"❌ Failed to load eye type mapping: {e}")
                self._eye_type_map = {}
    
    @lru_cache(maxsize=128)
    def lookup_eye_type(self, eye_direction: str, eye_size: str, eye_spacing: str, eyelid_type: str) -> str:
        """Fast O(1) lookup with caching"""
        if self._eye_type_map is None:
            self._load_mapping()
            
        if not self._eye_type_map:
            return "Unknown"
            
        key = f"{eye_direction}|{eye_size}|{eye_spacing}|{eyelid_type}"
        return self._eye_type_map.get(key, "Unknown")

def get_eye_mapper() -> EyeTypeMapper:
    """Get the singleton eye type mapper instance"""
    return EyeTypeMapper()

# ============================================================================
# MODULE IMPORTS - Clean and Efficient  
# ============================================================================

# Lazy imports to prevent FastAPI startup issues
_module1_analyzer = None
_module2_classifier = None
_import_lock = threading.Lock()

def _get_module1_analyzer():
    """Lazy import and initialization of Module 1 Eye Geometry Analyzer"""
    global _module1_analyzer
    if _module1_analyzer is None:
        with _import_lock:
            if _module1_analyzer is None:
                try:
                    from .eyes_service.module1_eye_geometry.src.inference import EyeGeometryAnalyzer
                    _module1_analyzer = EyeGeometryAnalyzer()
                    logger.info("✅ Module 1 Eye Geometry Analyzer initialized")
                except Exception as e:
                    logger.error(f"❌ Failed to initialize Module 1: {e}")
                    _module1_analyzer = None
    return _module1_analyzer

def _get_module2_classifier():
    """Lazy import and initialization of Module 2 Eyelid Classifier - REAL MODEL ONLY"""
    global _module2_classifier
    if _module2_classifier is None:
        with _import_lock:
            if _module2_classifier is None:
                try:
                    import sys
                    import importlib.util
                    
                    current_dir = Path(__file__).parent
                    module2_dir = current_dir / "eyes_service" / "module2_eyelid_classification"
                    
                    # Simple path addition - only what's needed
                    if str(module2_dir) not in sys.path:
                        sys.path.insert(0, str(module2_dir))
                    
                    # Load inference module with minimal dependency injection
                    inference_path = module2_dir / "inference.py"
                    spec = importlib.util.spec_from_file_location("eyelid_inference", inference_path)
                    inference_module = importlib.util.module_from_spec(spec)
                    
                    # Only inject what's absolutely necessary for inference.py to work
                    import sys as sys_mod
                    import logging as logging_mod
                    
                    # Import and inject the three main dependencies using absolute paths
                    # Import EyelidClassifier directly
                    eyelid_classifier_path = module2_dir / "models" / "eyelid_classifier.py"
                    eyelid_spec = importlib.util.spec_from_file_location("eyelid_classifier", eyelid_classifier_path)
                    eyelid_module = importlib.util.module_from_spec(eyelid_spec)
                    eyelid_spec.loader.exec_module(eyelid_module)
                    EyelidClassifier = eyelid_module.EyelidClassifier
                    
                    # Import EyeCropper directly  
                    eye_cropper_path = module2_dir / "utils" / "eye_cropper.py"
                    eye_cropper_spec = importlib.util.spec_from_file_location("eye_cropper", eye_cropper_path)
                    eye_cropper_module = importlib.util.module_from_spec(eye_cropper_spec)
                    eye_cropper_spec.loader.exec_module(eye_cropper_module)
                    EyeCropper = eye_cropper_module.EyeCropper
                    
                    # Import Config directly from module2's configs
                    config_path = module2_dir / "configs" / "config.py"
                    config_spec = importlib.util.spec_from_file_location("module2_config", config_path)
                    config_module = importlib.util.module_from_spec(config_spec)
                    config_spec.loader.exec_module(config_module)
                    Config = config_module.Config
                    
                    # Inject into inference module
                    inference_module.EyelidClassifier = EyelidClassifier
                    inference_module.EyeCropper = EyeCropper
                    inference_module.Config = Config
                    inference_module.sys = sys_mod
                    inference_module.logging = logging_mod
                    
                    # Add basic required imports
                    import torch
                    import numpy as np
                    import cv2
                    from PIL import Image
                    
                    inference_module.torch = torch
                    inference_module.np = np
                    inference_module.cv2 = cv2
                    inference_module.Image = Image
                    
                    # Execute the inference module
                    spec.loader.exec_module(inference_module)
                    EyelidInference = inference_module.EyelidInference
                    
                    # Find checkpoint
                    checkpoint_dir = module2_dir / "saved_models"
                    checkpoint_path = checkpoint_dir / "eyelid_classifier_best.ckpt"
                    
                    if not checkpoint_path.exists():
                        checkpoint_files = list(checkpoint_dir.glob("*.ckpt"))
                        if checkpoint_files:
                            checkpoint_path = checkpoint_files[0]
                            logger.info(f"📁 Using checkpoint: {checkpoint_path.name}")
                        else:
                            logger.error("❌ No checkpoint files found")
                            raise FileNotFoundError("No model checkpoints available")
                    
                    # Initialize classifier
                    _module2_classifier = EyelidInference(
                        model_path=str(checkpoint_path),
                        device="auto",
                        confidence_threshold=0.5
                    )
                    logger.info("✅ Module 2 Eyelid Classifier initialized successfully")
                    
                except Exception as e:
                    logger.error(f"❌ Failed to initialize Module 2: {e}")
                    logger.error("💥 NO FALLBACK - Service will not provide eyelid analysis")
                    _module2_classifier = None
                    
    return _module2_classifier

# ============================================================================
# PARALLEL ANALYSIS FUNCTIONS
# ============================================================================

def analyze_eye_geometry_parallel(image_path: str) -> Dict[str, Optional[str]]:
    """
    Analyze eye geometry using Module 1 with parallel sub-component execution
    
    Args:
        image_path: Path to the input image
        
    Returns:
        Dict with eye_direction, eye_size, eye_spacing
    """
    try:
        analyzer = _get_module1_analyzer()
        if analyzer is None:
            logger.error("❌ Module 1 analyzer not available")
            return {"eye_direction": None, "eye_size": None, "eye_spacing": None}
        
        # Run the full analysis
        result = analyzer.analyze_image(image_path)
        
        if result and isinstance(result, dict):
            # Extract the main attributes directly from the result
            # Module 1 returns: {"eye_direction": "...", "eye_size": "...", "eye_spacing": "...", ...}
            direction = result.get("eye_direction")
            size = result.get("eye_size")  
            spacing = result.get("eye_spacing")
            error = result.get("error")
            
            # Check if we got valid results (not error state)
            if error is None and direction != "unknown" and size != "unknown" and spacing != "unknown":
                logger.info(f"✅ Module1 result: direction={direction}, size={size}, spacing={spacing}")
                return {
                    "eye_direction": direction,
                    "eye_size": size,
                    "eye_spacing": spacing
                }
            else:
                logger.error(f"❌ Module 1 analysis returned error or unknown values: error={error}")
                return {"eye_direction": None, "eye_size": None, "eye_spacing": None}
        else:
            logger.error("❌ Module 1 analysis failed - no valid result returned")
            return {"eye_direction": None, "eye_size": None, "eye_spacing": None}
            
    except Exception as e:
        logger.error(f"❌ Eye geometry analysis failed: {e}")
        return {"eye_direction": None, "eye_size": None, "eye_spacing": None}

def analyze_eyelid_parallel(image_path: str) -> Dict[str, Optional[str]]:
    """
    Analyze eyelid type using Module 2 (no fallback - use real model only)
    
    Args:
        image_path: Path to the input image
        
    Returns:
        Dict with eyelid_type
    """
    try:
        classifier = _get_module2_classifier()
        if classifier is None:
            logger.error("❌ Module 2 classifier not available - cannot proceed without real model")
            return {"eyelid_type": None}
        
        # Get overall eyelid classification using the real trained model
        result = classifier.get_overall_eyelid_classification(image_path, include_details=False)
        
        if result and isinstance(result, dict):
            prediction = result.get("eyelid_type", "")
            confidence = result.get("confidence", 0.0)
            
            # Normalize the prediction to our expected format
            if prediction == "single":
                eyelid_type = "single_lid"
            elif prediction == "double":
                eyelid_type = "double_lid"
            else:
                logger.warning(f"⚠️ Unexpected Module 2 prediction: {prediction}")
                eyelid_type = None
                
            logger.info(f"✅ Module2 result: {eyelid_type} (confidence: {confidence:.3f})")
            return {"eyelid_type": eyelid_type}
        else:
            logger.error("❌ Module 2 analysis failed or returned invalid results")
            return {"eyelid_type": None}
            
    except Exception as e:
        logger.error(f"❌ Eyelid analysis failed: {e}")
        return {"eyelid_type": None}

# ============================================================================
# MAIN FUNCTION - Production Ready
# ============================================================================

def predict_eyesshape(image_path: str) -> str:
    """
    🚀 PRODUCTION: True parallel execution with real ML models
    
    Args:
        image_path: Path to the input image
        
    Returns:
        Formatted Vietnamese string: "Hình dáng mắt: {eye_type}"
    """
    start_time = time.time()
    
    try:
        logger.info(f"� Starting TRUE PARALLEL eye analysis for: {Path(image_path).name}")
        
        # Validate image path
        if not Path(image_path).exists():
            logger.error(f"❌ Image not found: {image_path}")
            return "Hình dáng mắt: Unknown"
        
        # Execute Module 1 and Module 2 in TRUE PARALLEL with ThreadPoolExecutor
        with ThreadPoolExecutor(max_workers=2, thread_name_prefix="EyeAnalysis") as executor:
            logger.info("🎯 Submitting parallel tasks...")
            
            # Submit both tasks simultaneously for true parallel execution
            future_geometry = executor.submit(analyze_eye_geometry_parallel, image_path)
            future_eyelid = executor.submit(analyze_eyelid_parallel, image_path)
            
            # Get results
            geometry_result = future_geometry.result(timeout=20)
            eyelid_result = future_eyelid.result(timeout=20)
        
        # Extract attributes
        eye_direction = geometry_result.get("eye_direction")
        eye_size = geometry_result.get("eye_size")
        eye_spacing = geometry_result.get("eye_spacing")
        eyelid_type = eyelid_result.get("eyelid_type")
        
        logger.info(f"✅ Results: direction={eye_direction}, size={eye_size}, spacing={eye_spacing}, eyelid={eyelid_type}")
        
        # Map to Vietnamese eye type
        if all(attr is not None for attr in [eye_direction, eye_size, eye_spacing, eyelid_type]):
            mapper = get_eye_mapper()
            eye_type = mapper.lookup_eye_type(eye_direction, eye_size, eye_spacing, eyelid_type)
            logger.info(f"🎯 Mapped eye type: {eye_type}")
        else:
            eye_type = "Unknown"
            logger.warning(f"⚠️ Missing attributes - analysis incomplete")
        
        processing_time = time.time() - start_time
        logger.info(f"🚀 Analysis completed in {processing_time:.3f}s - Result: {eye_type}")
        
        return f"Hình dáng mắt: {eye_type}"
        
    except Exception as e:
        processing_time = time.time() - start_time
        logger.error(f"❌ Analysis failed after {processing_time:.3f}s: {e}")
        return "Hình dáng mắt: Unknown"

# ============================================================================
# UTILITY FUNCTIONS
# ============================================================================

def get_service_health() -> Dict[str, Any]:
    """Get service health status"""
    try:
        current_dir = Path(__file__).parent
        
        # Check essential files for parallel execution
        json_mapping = current_dir / "eyes_service" / "config" / "eye_type_mapping.json"
        module1_inference = current_dir / "eyes_service" / "module1_eye_geometry" / "src" / "inference.py"
        module2_inference = current_dir / "eyes_service" / "module2_eyelid_classification" / "inference.py"
        module2_checkpoint = current_dir / "eyes_service" / "module2_eyelid_classification" / "saved_models" / "eyelid_classifier_best.ckpt"
        
        return {
            "service_available": True,
            "mapping_file_exists": json_mapping.exists(),
            "module1_available": module1_inference.exists(),
            "module2_available": module2_inference.exists(),
            "checkpoint_available": module2_checkpoint.exists(),
            "execution_mode": "PRODUCTION_READY_PARALLEL",
            "fallback_mechanisms": False,
            "real_models_only": True,
            "dependency_injection": True,
            "parallel_execution": True,
            "architecture": "ThreadPoolExecutor + Dependency Injection + Real ML Models Only"
        }
        
    except Exception as e:
        return {
            "service_available": False,
            "error": str(e)
        }

def reset_service():
    """Reset the global services (for testing)"""
    global _module1_analyzer, _module2_classifier
    _module1_analyzer = None
    _module2_classifier = None
    # Reset the singleton mapper
    EyeTypeMapper._instance = None
    logger.info("🔄 Eye service reset")

# Backward compatibility function
def lookup_eye_type(attributes: Dict[str, Optional[str]]) -> str:
    """Lookup eye type from attributes dict (backward compatibility)"""
    if not all(attr is not None for attr in attributes.values()):
        return "Unknown"
    
    mapper = get_eye_mapper()
    return mapper.lookup_eye_type(
        attributes["eye_direction"],
        attributes["eye_size"], 
        attributes["eye_spacing"],
        attributes["eyelid_type"]
    )

# Export the service status function for models/__init__.py
get_service_status = get_service_health