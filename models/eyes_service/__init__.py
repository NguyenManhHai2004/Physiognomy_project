"""
Eyes Service Package
Combined eye analysis modules for facial feature recognition
"""

__version__ = "1.0.0"

# Module exports
try:
    from .module1_eye_geometry import EyeGeometryAnalyzer
except ImportError:
    EyeGeometryAnalyzer = None

try:
    from .module2_eyelid_classification.inference import EyelidInference
except ImportError:
    EyelidInference = None

__all__ = ["EyeGeometryAnalyzer", "EyelidInference"]
