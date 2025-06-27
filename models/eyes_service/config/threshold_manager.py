"""
Configuration and threshold management for Project_v4.

This module provides industrial-standard configuration management with:
- Environment-based configuration loading
- Dynamic threshold updates  
- Validation and fallback mechanisms
- Team-friendly development workflow
"""

import os
import yaml
import logging
from pathlib import Path
from typing import Dict, Any, Optional, List
from dataclasses import dataclass
import copy


@dataclass
class ValidationResult:
    """Result of configuration validation."""
    is_valid: bool
    errors: List[str]
    warnings: List[str]


class ConfigurationError(Exception):
    """Raised when configuration is invalid or cannot be loaded."""
    pass


class ThresholdManager:
    """
    Manages configuration and thresholds for Project_v4.
    
    Features:
    - Environment-based configuration (development/production/custom)
    - Automatic fallback to default values
    - Configuration validation
    - Hot-reload capabilities for development
    - Team-friendly custom configurations
    """
    
    def __init__(self, 
                 config_path: Optional[str] = None,
                 environment: Optional[str] = None,
                 validate: bool = True):
        """
        Initialize threshold manager.
        
        Args:
            config_path: Explicit path to config file (overrides environment)
            environment: Environment name (development/production/default)
            validate: Whether to validate configuration on load
        """
        self.logger = logging.getLogger(__name__)
        
        # Determine configuration source
        self.environment = environment or os.getenv('PROJECT_V4_ENV', 'development')
        self.config_path = config_path or os.getenv('PROJECT_V4_CONFIG_PATH')
        
        # Set up paths
        self.project_root = Path(__file__).parent.parent
        self.config_dir = self.project_root / "config"
        
        # Load configuration
        self.config = self._load_configuration()
        
        # Validate if requested
        if validate:
            validation_result = self.validate_configuration()
            if not validation_result.is_valid:
                raise ConfigurationError(f"Configuration validation failed: {validation_result.errors}")
            
            if validation_result.warnings:
                for warning in validation_result.warnings:
                    self.logger.warning(f"Config warning: {warning}")
        
        self.logger.info(f"Configuration loaded: {self._get_config_source()}")
    
    def _load_configuration(self) -> Dict[str, Any]:
        """Load configuration with fallback mechanism."""
        
        # Priority order for configuration loading
        config_sources = self._get_config_sources()
        
        config = None
        source_used = None
        
        for source_name, source_path in config_sources:
            try:
                if source_path.exists():
                    with open(source_path, 'r', encoding='utf-8') as f:
                        config = yaml.safe_load(f)
                    source_used = source_name
                    break
            except Exception as e:
                self.logger.warning(f"Failed to load {source_name} config from {source_path}: {e}")
                continue
        
        if config is None:
            raise ConfigurationError("No valid configuration file found")
        
        # Merge with default configuration for missing values
        default_config = self._load_default_config()
        merged_config = self._deep_merge(default_config, config)
        
        self._config_source = source_used
        return merged_config
    
    def _get_config_sources(self) -> List[tuple]:
        """Get prioritized list of configuration sources."""
        sources = []
        
        # 1. Explicit path (highest priority)
        if self.config_path:
            sources.append(("explicit", Path(self.config_path)))
        
        # 2. Environment-specific config
        env_config = self.config_dir / f"{self.environment}.yaml"
        sources.append((f"environment_{self.environment}", env_config))
        
        # 3. User custom config (for team development)
        username = os.getenv('USERNAME', os.getenv('USER', 'unknown'))
        custom_config = self.config_dir / "custom" / f"{username}_experiment.yaml"
        sources.append(("custom_user", custom_config))
        
        # 4. Default config (fallback)
        default_config = self.config_dir / "default.yaml"
        sources.append(("default", default_config))
        
        return sources
    
    def _load_default_config(self) -> Dict[str, Any]:
        """Load default configuration as fallback."""
        default_path = self.config_dir / "default.yaml"
        
        try:
            with open(default_path, 'r', encoding='utf-8') as f:
                return yaml.safe_load(f)
        except Exception as e:
            raise ConfigurationError(f"Cannot load default configuration: {e}")
    
    def _deep_merge(self, base: Dict, override: Dict) -> Dict:
        """Deep merge two dictionaries, with override taking precedence."""
        result = copy.deepcopy(base)
        
        for key, value in override.items():
            if key in result and isinstance(result[key], dict) and isinstance(value, dict):
                result[key] = self._deep_merge(result[key], value)
            else:
                result[key] = value
        
        return result
    
    def _get_config_source(self) -> str:
        """Get human-readable description of config source."""
        return getattr(self, '_config_source', 'unknown')
      # Getter methods for specific configuration sections
    def get_eye_shape_config(self) -> Dict[str, Any]:
        """Get eye shape classification configuration."""
        return self.config.get('eye_shape', {})
    
    def get_eye_direction_config(self) -> Dict[str, Any]:
        """Get eye direction classification configuration."""
        return self.config.get('eye_direction', {})
    
    def get_eye_spacing_config(self) -> Dict[str, Any]:
        """Get eye spacing classification configuration."""
        return self.config.get('eye_spacing', {})
    
    # Legacy method names for backward compatibility
    def get_eye_shape_thresholds(self) -> Dict[str, Any]:
        """Get eye shape thresholds (legacy method name)."""
        return self.get_eye_shape_config()
    
    def get_eye_direction_thresholds(self) -> Dict[str, Any]:
        """Get eye direction thresholds (legacy method name)."""
        return self.get_eye_direction_config()
    
    def get_eye_spacing_thresholds(self) -> Dict[str, Any]:
        """Get eye spacing thresholds (legacy method name)."""
        return self.get_eye_spacing_config()
    
    def get_general_config(self) -> Dict[str, Any]:
        """Get general processing configuration."""
        return self.config.get('general', {})
    
    def get_mediapipe_config(self) -> Dict[str, Any]:
        """Get MediaPipe configuration."""
        return self.config.get('mediapipe', {})
    
    def get_processing_config(self) -> Dict[str, Any]:
        """Get general processing configuration."""
        return self.config.get('processing', {})
    
    def get_logging_config(self) -> Dict[str, Any]:
        """Get logging configuration."""
        return self.config.get('logging', {})
    
    def get_integration_config(self) -> Dict[str, Any]:
        """Get integration configuration."""
        return self.config.get('integration', {})
    
    # Dynamic configuration methods
    def reload_configuration(self) -> bool:
        """
        Reload configuration from disk.
        
        Returns:
            True if reload successful, False otherwise
        """
        try:
            old_config = self.config.copy()
            self.config = self._load_configuration()
            
            self.logger.info("Configuration reloaded successfully")
            return True
            
        except Exception as e:
            self.logger.error(f"Failed to reload configuration: {e}")
            self.config = old_config  # Restore previous config
            return False
    
    def update_threshold(self, module: str, category: str, key: str, value: Any) -> bool:
        """
        Update a specific threshold value.
        
        Args:
            module: Module name (e.g., 'module1_eye_geometry')
            category: Category name (e.g., 'eye_shape') 
            key: Threshold key (e.g., 'almond_aspect_ratio_max')
            value: New threshold value
            
        Returns:
            True if update successful, False otherwise
        """
        try:
            if module not in self.config:
                self.config[module] = {}
            if category not in self.config[module]:
                self.config[module][category] = {}
            
            old_value = self.config[module][category].get(key)
            self.config[module][category][key] = value
            
            # Validate the change
            validation_result = self.validate_configuration()
            if not validation_result.is_valid:
                # Rollback
                if old_value is not None:
                    self.config[module][category][key] = old_value
                else:
                    del self.config[module][category][key]
                
                self.logger.error(f"Threshold update validation failed: {validation_result.errors}")
                return False
            
            self.logger.info(f"Updated {module}.{category}.{key}: {old_value} -> {value}")
            return True
            
        except Exception as e:
            self.logger.error(f"Failed to update threshold: {e}")
            return False
    
    # Validation methods
    def validate_configuration(self) -> ValidationResult:
        """
        Validate current configuration.
        
        Returns:
            ValidationResult with validation status and messages
        """
        errors = []
        warnings = []
        
        try:
            # Validate eye shape thresholds
            eye_shape = self.get_eye_shape_config()
            if eye_shape:
                errors.extend(self._validate_eye_shape_config(eye_shape))
            
            # Validate eye direction thresholds
            eye_direction = self.get_eye_direction_config()
            if eye_direction:
                errors.extend(self._validate_eye_direction_config(eye_direction))
            
            # Validate eye spacing thresholds
            eye_spacing = self.get_eye_spacing_config()
            if eye_spacing:
                errors.extend(self._validate_eye_spacing_config(eye_spacing))
            
            # Validate processing config
            processing = self.get_processing_config()
            if processing:
                errors.extend(self._validate_processing_config(processing))
            
        except Exception as e:
            errors.append(f"Validation error: {e}")
        
        return ValidationResult(
            is_valid=len(errors) == 0,
            errors=errors,
            warnings=warnings
        )
    
    def _validate_eye_shape_config(self, config: Dict[str, Any]) -> List[str]:
        """Validate eye shape configuration."""
        errors = []
        
        # Check required fields
        required_fields = ['almond_aspect_ratio_max', 'almond_eccentricity_min', 
                          'round_aspect_ratio_min', 'round_eccentricity_max']
        
        for field in required_fields:
            if field not in config:
                errors.append(f"Missing required eye_shape field: {field}")
        
        # Check value ranges
        if 'almond_aspect_ratio_max' in config:
            val = config['almond_aspect_ratio_max']
            if not 0.1 <= val <= 1.0:
                errors.append(f"almond_aspect_ratio_max must be 0.1-1.0, got {val}")
        
        if 'almond_eccentricity_min' in config:
            val = config['almond_eccentricity_min']
            if not 0.0 <= val <= 1.0:
                errors.append(f"almond_eccentricity_min must be 0.0-1.0, got {val}")
        
        # Check logical consistency
        if ('almond_aspect_ratio_max' in config and 'round_aspect_ratio_min' in config):
            if config['almond_aspect_ratio_max'] >= config['round_aspect_ratio_min']:
                errors.append("almond_aspect_ratio_max should be < round_aspect_ratio_min")
        
        return errors
    
    def _validate_eye_direction_config(self, config: Dict[str, Any]) -> List[str]:
        """Validate eye direction configuration."""
        errors = []
        
        # Check angle ranges
        for angle_field in ['upturn_angle_min', 'downturn_angle_max']:
            if angle_field in config:
                val = config[angle_field]
                if not -45 <= val <= 45:
                    errors.append(f"{angle_field} should be -45 to 45 degrees, got {val}")
        
        # Check logical consistency
        if ('upturn_angle_min' in config and 'downturn_angle_max' in config):
            if config['upturn_angle_min'] <= config['downturn_angle_max']:
                errors.append("upturn_angle_min should be > downturn_angle_max")
        
        return errors
    
    def _validate_eye_spacing_config(self, config: Dict[str, Any]) -> List[str]:
        """Validate eye spacing configuration."""
        errors = []
        
        # Check ratio ranges
        for ratio_field in ['close_set_ratio_max', 'wide_set_ratio_min']:
            if ratio_field in config:
                val = config[ratio_field]
                if not 0.1 <= val <= 0.8:
                    errors.append(f"{ratio_field} should be 0.1-0.8, got {val}")
        
        # Check logical consistency
        if ('close_set_ratio_max' in config and 'wide_set_ratio_min' in config):
            if config['close_set_ratio_max'] >= config['wide_set_ratio_min']:
                errors.append("close_set_ratio_max should be < wide_set_ratio_min")
        
        return errors
    
    def _validate_processing_config(self, config: Dict[str, Any]) -> List[str]:
        """Validate processing configuration."""
        errors = []
        
        # Check confidence thresholds
        if 'min_confidence_threshold' in config:
            val = config['min_confidence_threshold']
            if not 0.0 <= val <= 1.0:
                errors.append(f"min_confidence_threshold must be 0.0-1.0, got {val}")
        
        # Check time limits
        if 'max_processing_time' in config:
            val = config['max_processing_time']
            if not 0.1 <= val <= 60.0:
                errors.append(f"max_processing_time should be 0.1-60.0 seconds, got {val}")
        
        return errors
    
    # Utility methods
    def export_configuration(self, output_path: str) -> bool:
        """
        Export current configuration to file.
        
        Args:
            output_path: Path to save configuration
            
        Returns:
            True if export successful, False otherwise
        """
        try:
            output_path = Path(output_path)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            
            with open(output_path, 'w', encoding='utf-8') as f:
                yaml.dump(self.config, f, default_flow_style=False, indent=2)
            
            self.logger.info(f"Configuration exported to: {output_path}")
            return True
            
        except Exception as e:
            self.logger.error(f"Failed to export configuration: {e}")
            return False
    
    def get_configuration_info(self) -> Dict[str, Any]:
        """Get information about current configuration."""
        return {
            "source": self._get_config_source(),
            "environment": self.environment,
            "config_path": str(self.config_path) if self.config_path else None,
            "project_root": str(self.project_root),
            "config_dir": str(self.config_dir),
            "validation_status": self.validate_configuration().is_valid
        }
