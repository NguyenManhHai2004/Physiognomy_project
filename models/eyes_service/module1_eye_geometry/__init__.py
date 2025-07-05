"""
Module 1: Eye Geometry Analysis Package
Eye geometry analysis for facial feature recognition
"""

__version__ = "1.0.0"

# Main exports
try:
    from .src.inference import EyeGeometryAnalyzer
    __all__ = ["EyeGeometryAnalyzer"]
except ImportError:
    # Fallback if imports fail
    __all__ = []
