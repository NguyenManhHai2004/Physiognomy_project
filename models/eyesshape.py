"""
Eyes Analysis Service - Combined Module 1 & 2

This module provides comprehensive eye analysis functionality combining:
- Module 1: Eye Geometry Analysis (eye_direction, eye_size, eye_spacing)
- Module 2: Eyelid Classification (eyelid_type)

Returns structured JSON response with all 4 key attributes.

Architecture:
- ModuleLoader: Dynamic module loading with fallback mechanisms
- EyesAnalysisService: Core service orchestrating both modules
- Clean separation of concerns with proper error handling
"""

import logging
import json
import sys
import traceback
from pathlib import Path
from typing import Dict, Any, Optional, Union
from abc import ABC, abstractmethod

# Configure logging for better debugging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class ModuleLoader:
    """Dynamic module loader with fallback mechanisms and proper path handling"""
    
    def __init__(self, base_path: Path):
        self.base_path = base_path
        self.eyes_service_path = base_path / "eyes_service"
        self._setup_paths()
    
    def _setup_paths(self):
        """Setup Python paths for module imports"""
        paths_to_add = [
            str(self.base_path),
            str(self.eyes_service_path),
            str(self.eyes_service_path / "module1_eye_geometry"),
            str(self.eyes_service_path / "module1_eye_geometry" / "src"),
            str(self.eyes_service_path / "module2_eyelid_classification"),
        ]
        
        for path in paths_to_add:
            if path not in sys.path:
                sys.path.insert(0, path)
        
        logger.debug(f"Added paths to sys.path: {paths_to_add}")
    
    def load_eye_geometry_analyzer(self):
        """Load Module 1: Eye Geometry Analyzer with multiple import strategies"""
        strategies = [
            # Strategy 1: Direct import from eyes_service
            lambda: self._import_from_path("eyes_service.module1_eye_geometry.src.inference", "EyeGeometryAnalyzer"),
            # Strategy 2: Relative import
            lambda: self._import_from_path("module1_eye_geometry.src.inference", "EyeGeometryAnalyzer"),
            # Strategy 3: Direct path import
            lambda: self._direct_path_import("module1_eye_geometry/src/inference.py", "EyeGeometryAnalyzer"),
        ]
        
        return self._try_import_strategies("Eye Geometry Analyzer", strategies)
    
    def load_eyelid_classifier(self):
        """Load Module 2: Eyelid Classifier with multiple import strategies"""
        strategies = [
            # Strategy 1: Direct import from eyes_service
            lambda: self._import_from_path("eyes_service.module2_eyelid_classification.inference", "EyelidInference"),
            # Strategy 2: Relative import
            lambda: self._import_from_path("module2_eyelid_classification.inference", "EyelidInference"),
            # Strategy 3: Direct path import
            lambda: self._direct_path_import("module2_eyelid_classification/inference.py", "EyelidInference"),
        ]
        
        return self._try_import_strategies("Eyelid Classifier", strategies)
    
    def _try_import_strategies(self, module_name: str, strategies: list):
        """Try multiple import strategies until one succeeds"""
        for i, strategy in enumerate(strategies, 1):
            try:
                result = strategy()
                if result:
                    logger.info(f"{module_name} loaded successfully using strategy {i}")
                    return result
            except Exception as e:
                logger.debug(f"{module_name} strategy {i} failed: {e}")
                continue
        
        logger.error(f"All import strategies failed for {module_name}")
        return None
    
    def _import_from_path(self, module_path: str, class_name: str):
        """Import class from module path"""
        try:
            module = __import__(module_path, fromlist=[class_name])
            return getattr(module, class_name)
        except (ImportError, AttributeError) as e:
            logger.debug(f"Import from {module_path} failed: {e}")
            return None
    
    def _direct_path_import(self, relative_path: str, class_name: str):
        """Direct import from file path using importlib"""
        try:
            import importlib.util
            full_path = self.eyes_service_path / relative_path
            
            if not full_path.exists():
                logger.debug(f"File not found: {full_path}")
                return None
            
            spec = importlib.util.spec_from_file_location("temp_module", full_path)
            if spec is None:
                return None
                
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            return getattr(module, class_name, None)
            
        except Exception as e:
            logger.debug(f"Direct path import failed for {relative_path}: {e}")
            return None


class BaseAnalyzer(ABC):
    """Base class for all analyzer components"""
    
    @abstractmethod
    def analyze(self, image_path: str) -> Dict[str, Any]:
        """Analyze image and return results"""
        pass
    
    @abstractmethod
    def is_available(self) -> bool:
        """Check if analyzer is properly initialized and available"""
        pass


class EyeGeometryAnalyzerAdapter(BaseAnalyzer):
    """Adapter for Module 1: Eye Geometry Analysis"""
    
    def __init__(self, analyzer_class):
        self.analyzer_class = analyzer_class
        self.analyzer = None
        self._initialize()
    
    def _initialize(self):
        """Initialize the analyzer with proper error handling"""
        try:
            if self.analyzer_class:
                self.analyzer = self.analyzer_class()
                logger.info("Eye Geometry Analyzer initialized successfully")
            else:
                logger.warning("Eye Geometry Analyzer class not available")
        except Exception as e:
            logger.error(f"Failed to initialize Eye Geometry Analyzer: {e}")
            logger.debug(traceback.format_exc())
            self.analyzer = None
    
    def analyze(self, image_path: str) -> Dict[str, Any]:
        """Analyze eye geometry from image"""
        if not self.is_available():
            return {"eye_direction": None, "eye_size": None, "eye_spacing": None}
        
        try:
            result = self.analyzer.analyze_image(image_path)
            return {
                "eye_direction": result.get("eye_direction"),
                "eye_size": result.get("eye_size"),  # Use eye_size from the updated analyzer
                "eye_spacing": result.get("eye_spacing")
            }
        except Exception as e:
            logger.error(f"Eye geometry analysis failed: {e}")
            logger.debug(traceback.format_exc())
            return {"eye_direction": None, "eye_size": None, "eye_spacing": None}
    
    def is_available(self) -> bool:
        """Check if analyzer is available"""
        return self.analyzer is not None


class EyelidClassifierAdapter(BaseAnalyzer):
    """Adapter for Module 2: Eyelid Classification"""
    
    def __init__(self, classifier_class):
        self.classifier_class = classifier_class
        self.classifier = None
        self._initialize()
    
    def _initialize(self):
        """Initialize the classifier with proper error handling"""
        try:
            if self.classifier_class:
                self.classifier = self._create_classifier_instance()
                if self.classifier:
                    logger.info("Eyelid Classifier initialized successfully")
                else:
                    logger.warning("Eyelid Classifier initialization returned None")
            else:
                logger.warning("Eyelid Classifier class not available")
        except Exception as e:
            logger.error(f"Failed to initialize Eyelid Classifier: {e}")
            logger.debug(traceback.format_exc())
            self.classifier = None
    
    def _create_classifier_instance(self):
        """Create classifier instance with automatic checkpoint loading"""
        try:
            # Try to create without model path first (auto-loading)
            classifier = self.classifier_class()
            
            # If no model loaded automatically, try to load available checkpoint
            if hasattr(classifier, 'model') and classifier.model is None:
                checkpoint_path = self._find_best_checkpoint()
                if checkpoint_path:
                    logger.info(f"Loading checkpoint: {checkpoint_path.name}")
                    if hasattr(classifier, 'load_model'):
                        classifier.load_model(str(checkpoint_path))
                    else:
                        # Try initialization with model path
                        classifier = self.classifier_class(model_path=str(checkpoint_path))
            
            return classifier
            
        except Exception as e:
            logger.error(f"Failed to create classifier instance: {e}")
            return None
    
    def _find_best_checkpoint(self) -> Optional[Path]:
        """Find the best available checkpoint"""
        try:
            current_dir = Path(__file__).parent
            checkpoint_dir = current_dir / "eyes_service" / "module2_eyelid_classification" / "checkpoints"
            
            if not checkpoint_dir.exists():
                logger.debug(f"Checkpoint directory not found: {checkpoint_dir}")
                return None
            
            checkpoint_files = list(checkpoint_dir.glob("*.ckpt"))
            if checkpoint_files:
                # Return the first available checkpoint (could be enhanced with selection logic)
                return checkpoint_files[0]
            else:
                logger.debug("No .ckpt files found in checkpoint directory")
                return None
                
        except Exception as e:
            logger.error(f"Error finding checkpoint: {e}")
            return None
    
    def analyze(self, image_path: str) -> Dict[str, Any]:
        """Analyze eyelid type from image"""
        if not self.is_available():
            logger.warning("Eyelid classifier not available")
            return {"eyelid_type": None}
        
        logger.info(f"EyelidClassifierAdapter: Analyzing image: {image_path}")
        
        try:
            # Ensure we're passing the correct image path
            from pathlib import Path
            path = Path(image_path)
            if not path.exists():
                logger.error(f"Image file does not exist: {image_path}")
                return {"eyelid_type": None}
            
            logger.info(f"Calling classifier.predict with image: {image_path}")
            result = self.classifier.predict(image_path)
            logger.info(f"Raw classifier result: {result}")
            
            # Convert prediction to standard format
            prediction = result.get('prediction', '') if isinstance(result, dict) else str(result)
            logger.info(f"Extracted prediction: {prediction}")
            
            if prediction == 'single':
                eyelid_type = "single_lid"
            elif prediction == 'double':
                eyelid_type = "double_lid"
            else:
                eyelid_type = None
            
            logger.info(f"Final eyelid_type: {eyelid_type}")
            return {"eyelid_type": eyelid_type}
            
        except Exception as e:
            logger.error(f"Eyelid classification failed: {e}")
            logger.debug(traceback.format_exc())
            return {"eyelid_type": None}
    
    def is_available(self) -> bool:
        """Check if classifier is available"""
        return self.classifier is not None


class EyesAnalysisService:
    """
    Combined eyes analysis service for both geometry and eyelid classification.
    
    This service orchestrates both Module 1 and Module 2 with proper error handling,
    fallback mechanisms, and clean architecture principles.
    """
    
    def __init__(self, base_path: Optional[Path] = None):
        """Initialize the combined service with dynamic module loading"""
        self.base_path = base_path or Path(__file__).parent
        self.module_loader = ModuleLoader(self.base_path)
        
        # Initialize analyzers
        self.eye_geometry_analyzer = None
        self.eyelid_classifier = None
        
        self._initialize_analyzers()
    
    def _initialize_analyzers(self):
        """Initialize both analyzers with proper error handling"""
        logger.info("Initializing Eyes Analysis Service...")
        
        # Initialize Eye Geometry Analyzer (Module 1)
        try:
            analyzer_class = self.module_loader.load_eye_geometry_analyzer()
            if analyzer_class:
                self.eye_geometry_analyzer = EyeGeometryAnalyzerAdapter(analyzer_class)
            else:
                logger.warning("Eye Geometry Analyzer class could not be loaded")
                self.eye_geometry_analyzer = EyeGeometryAnalyzerAdapter(None)
        except Exception as e:
            logger.error(f"Failed to initialize Eye Geometry Analyzer: {e}")
            self.eye_geometry_analyzer = EyeGeometryAnalyzerAdapter(None)
        
        # Initialize Eyelid Classifier (Module 2)
        try:
            classifier_class = self.module_loader.load_eyelid_classifier()
            if classifier_class:
                self.eyelid_classifier = EyelidClassifierAdapter(classifier_class)
            else:
                logger.warning("Eyelid Classifier class could not be loaded")
                self.eyelid_classifier = EyelidClassifierAdapter(None)
        except Exception as e:
            logger.error(f"Failed to initialize Eyelid Classifier: {e}")
            self.eyelid_classifier = EyelidClassifierAdapter(None)
        
        self._log_initialization_status()
    
    def _log_initialization_status(self):
        """Log the initialization status of both modules"""
        geometry_status = "✓" if self.eye_geometry_analyzer.is_available() else "✗"
        eyelid_status = "✓" if self.eyelid_classifier.is_available() else "✗"
        
        logger.info(f"Eyes Analysis Service Status:")
        logger.info(f"  - Eye Geometry Analyzer: {geometry_status}")
        logger.info(f"  - Eyelid Classifier: {eyelid_status}")
    
    def analyze_eyes(self, image_path: str) -> Dict[str, Any]:
        """
        Perform complete eye analysis combining both modules
        
        Args:
            image_path: Path to the input image
            
        Returns:
            Dictionary with 4 key attributes:
            - eye_direction: from Module 1
            - eye_size: from Module 1  
            - eye_spacing: from Module 1
            - eyelid_type: from Module 2
        """
        logger.debug(f"Starting eye analysis for: {image_path}")
        
        # Initialize result structure
        result = {
            "eye_direction": None,
            "eye_size": None,
            "eye_spacing": None,
            "eyelid_type": None
        }
        
        # Validate input
        if not self._validate_image_path(image_path):
            logger.error(f"Invalid image path: {image_path}")
            return result
        
        # Module 1: Eye Geometry Analysis
        geometry_result = self.eye_geometry_analyzer.analyze(image_path)
        result.update(geometry_result)
        
        # Module 2: Eyelid Classification
        eyelid_result = self.eyelid_classifier.analyze(image_path)
        result.update(eyelid_result)
        
        logger.debug(f"Analysis completed: {result}")
        return result
    
    def _validate_image_path(self, image_path: str) -> bool:
        """Validate that the image path exists and is readable"""
        try:
            path = Path(image_path)
            return path.exists() and path.is_file()
        except Exception as e:
            logger.error(f"Error validating image path: {e}")
            return False
    
    def get_service_status(self) -> Dict[str, Any]:
        """Get detailed status of the service and its components"""
        return {
            "service_available": True,
            "eye_geometry_available": self.eye_geometry_analyzer.is_available(),
            "eyelid_classifier_available": self.eyelid_classifier.is_available(),
            "modules_status": {
                "module1_eye_geometry": {
                    "available": self.eye_geometry_analyzer.is_available(),
                    "provides": ["eye_direction", "eye_size", "eye_spacing"]
                },
                "module2_eyelid_classification": {
                    "available": self.eyelid_classifier.is_available(),
                    "provides": ["eyelid_type"]
                }
            }
        }


# Global service instance with lazy initialization
_eyes_service: Optional[EyesAnalysisService] = None
_service_lock = None

def get_eyes_service() -> EyesAnalysisService:
    """
    Get or create the global eyes service instance with thread safety
    
    Returns:
        EyesAnalysisService: The global service instance
    """
    global _eyes_service, _service_lock
    
    if _service_lock is None:
        import threading
        _service_lock = threading.Lock()
    
    if _eyes_service is None:
        with _service_lock:
            if _eyes_service is None:  # Double-check locking pattern
                logger.info("Creating new EyesAnalysisService instance...")
                _eyes_service = EyesAnalysisService()
    
    return _eyes_service


def predict_eyesshape(image_path: str) -> Dict[str, Any]:
    """
    Predict comprehensive eye characteristics from an image.
    
    This is the main public interface for eye analysis, combining both 
    Module 1 (eye geometry) and Module 2 (eyelid classification).
    
    Args:
        image_path: Path to the input image
        
    Returns:
        Dictionary containing 4 key attributes:
        - eye_direction: Direction/orientation of eyes (from Module 1)
        - eye_size: Size of the eyes - small/medium/big (from Module 1)
        - eye_spacing: Spacing between the eyes (from Module 1)  
        - eyelid_type: Type of eyelid - single_lid/double_lid (from Module 2)
    """
    try:
        logger.debug(f"predict_eyesshape called with image_path: {image_path}")
        
        service = get_eyes_service()
        result = service.analyze_eyes(image_path)
        
        logger.debug(f"predict_eyesshape returning: {result}")
        return result
        
    except Exception as e:
        logger.error(f"Error in predict_eyesshape: {e}")
        logger.error(traceback.format_exc())
        
        # Return safe fallback result
        return {
            "eye_direction": None,
            "eye_size": None,
            "eye_spacing": None,
            "eyelid_type": None
        }


def predict_eyesshape_with_confidence(image_path: str) -> Dict[str, Any]:
    """
    Predict comprehensive eye characteristics from an image with confidence scores.
    
    This function returns the same results as predict_eyesshape but includes
    confidence scores and additional metadata for debugging and analysis.
    
    Args:
        image_path: Path to the input image
        
    Returns:
        Dictionary containing the standard 4 attributes plus confidence data:
        - eye_direction: Direction/orientation of eyes
        - eye_size: Size of the eyes - small/medium/big
        - eye_spacing: Spacing between the eyes
        - eyelid_type: Type of eyelid - single_lid/double_lid
        - confidence_scores: Raw confidence/probability scores from both modules
        - processing_metadata: Additional processing information
    """
    try:
        logger.debug(f"predict_eyesshape_with_confidence called with image_path: {image_path}")
        
        service = get_eyes_service()
        
        # Get basic results
        result = service.analyze_eyes(image_path)
        
        # Add confidence scores by calling the classifiers directly
        confidence_data = {
            "eye_geometry": None,
            "eyelid_classification": None
        }
        
        # Get eye geometry confidence if available
        if service.eye_geometry_analyzer.is_available():
            try:
                geometry_result = service.eye_geometry_analyzer.analyzer.analyze_image(image_path)
                if isinstance(geometry_result, dict) and "confidence_scores" in geometry_result:
                    confidence_data["eye_geometry"] = geometry_result["confidence_scores"]
            except Exception as e:
                logger.debug(f"Could not extract eye geometry confidence: {e}")
        
        # Get eyelid classification confidence if available
        if service.eyelid_classifier.is_available():
            try:
                eyelid_result = service.eyelid_classifier.classifier.predict(image_path)
                if isinstance(eyelid_result, dict):
                    confidence_data["eyelid_classification"] = {
                        "confidence": eyelid_result.get("confidence"),
                        "probabilities": eyelid_result.get("probabilities")
                    }
            except Exception as e:
                logger.debug(f"Could not extract eyelid classification confidence: {e}")
        
        # Combine results
        enhanced_result = {
            **result,
            "confidence_scores": confidence_data,
            "processing_metadata": {
                "image_path": image_path,
                "modules_available": {
                    "eye_geometry": service.eye_geometry_analyzer.is_available(),
                    "eyelid_classification": service.eyelid_classifier.is_available()
                }
            }
        }
        
        logger.debug(f"predict_eyesshape_with_confidence returning: {enhanced_result}")
        return enhanced_result
        
    except Exception as e:
        logger.error(f"Error in predict_eyesshape_with_confidence: {e}")
        logger.error(traceback.format_exc())
        
        # Return safe fallback result
        return {
            "eye_direction": None,
            "eye_size": None,
            "eye_spacing": None,
            "eyelid_type": None,
            "confidence_scores": {"eye_geometry": None, "eyelid_classification": None},
            "processing_metadata": {"error": str(e)}
        }


# Debug and utility functions
def get_service_status() -> Dict[str, Any]:
    """Get detailed status of the eyes analysis service"""
    try:
        service = get_eyes_service()
        return service.get_service_status()
    except Exception as e:
        logger.error(f"Error getting service status: {e}")
        return {
            "service_available": False,
            "error": str(e)
        }


def reset_service():
    """Reset the global service instance (useful for testing)"""
    global _eyes_service
    _eyes_service = None
    logger.info("Eyes service instance reset")


# For backward compatibility and testing
def test_service_integration(image_path: str = None) -> Dict[str, Any]:
    """
    Test the service integration with detailed diagnostic information
    
    Args:
        image_path: Optional test image path
        
    Returns:
        Dictionary with test results and diagnostic information
    """
    diagnostics = {
        "service_status": get_service_status(),
        "import_test": {},
        "analysis_test": {}
    }
    
    # Test imports
    try:
        service = get_eyes_service()
        diagnostics["import_test"]["success"] = True
        diagnostics["import_test"]["service_created"] = service is not None
    except Exception as e:
        diagnostics["import_test"]["success"] = False
        diagnostics["import_test"]["error"] = str(e)
    
    # Test analysis if image provided
    if image_path:
        try:
            result = predict_eyesshape(image_path)
            diagnostics["analysis_test"]["success"] = True
            diagnostics["analysis_test"]["result"] = result
            diagnostics["analysis_test"]["has_results"] = any(v is not None for v in result.values())
        except Exception as e:
            diagnostics["analysis_test"]["success"] = False
            diagnostics["analysis_test"]["error"] = str(e)
    
    return diagnostics