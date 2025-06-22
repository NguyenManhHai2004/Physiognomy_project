"""
Module 1: Eye Geometry Analysis
Landmark-based eye feature extraction system
"""

__version__ = "1.0.0"
__author__ = "Project_v4 Team"

# Import main classes when available
try:
    from .inference import EyeGeometryAnalyzer
    from .eye_shape import EyeShapeClassifier
    from .eye_direction import EyeDirectionClassifier
    from .eye_spacing import EyeSpacingClassifier
    from .geometry_utils import GeometryUtils
    from .landmark_extractor import LandmarkExtractor
    from .visualizer import EyeGeometryVisualizer
    
    __all__ = [
        "EyeGeometryAnalyzer",
        "EyeShapeClassifier", 
        "EyeDirectionClassifier",
        "EyeSpacingClassifier",
        "GeometryUtils",
        "LandmarkExtractor",
        "EyeGeometryVisualizer"
    ]
except ImportError as e:
    # Handle missing dependencies gracefully
    __all__ = []
    import warnings
    warnings.warn(f"Some dependencies missing for Module 1: {e}", ImportWarning)
