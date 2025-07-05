"""
Configuration Package for Eyes Service
Manages thresholds and configurations for eye analysis modules
"""

__version__ = "1.0.0"

try:
    from .threshold_manager import ThresholdManager
    __all__ = ["ThresholdManager"]
except ImportError:
    __all__ = []
