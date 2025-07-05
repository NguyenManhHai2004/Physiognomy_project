"""
Utility functions for the eyelid classification pipeline
"""

import os
import random
import numpy as np
import torch
import logging
from pathlib import Path
from PIL import Image, ImageOps
import cv2
from typing import Union, Tuple, List

# Try to import config, but make it optional for standalone usage
try:
    from configs.config import Config
except ImportError:
    # Define a minimal config class for standalone usage
    class Config:
        def __init__(self):
            pass
    print("Warning: Could not import Config class. Using minimal fallback.")

def setup_logging(log_dir: str = None, log_level: str = "INFO"):
    """Setup logging configuration"""
    if log_dir is None:
        log_dir = Path(__file__).parent.parent / "logs"
    
    # Ensure log directory exists
    log_dir = Path(log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    
    log_file = log_dir / "training.log"
    
    logging.basicConfig(
        level=getattr(logging, log_level),
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(log_file),
            logging.StreamHandler()
        ],
        force=True  # Override any existing configuration
    )
    return logging.getLogger(__name__)

def set_seed(seed: int = 42):
    """Set random seeds for reproducibility"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)

def ensure_dir(path: str):
    """Create directory if it doesn't exist"""
    Path(path).mkdir(parents=True, exist_ok=True)

def count_parameters(model):
    """Count trainable parameters in model"""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

def get_device():
    """Get available device (GPU/CPU)"""
    if torch.cuda.is_available():
        return torch.device('cuda')
    elif torch.backends.mps.is_available():  # Apple Silicon
        return torch.device('mps')
    else:
        return torch.device('cpu')

# Global configuration instance
try:
    config = Config()
except:
    config = None

def resize_images_in_folder(
    folder_path: Union[str, Path],
    target_size: Tuple[int, int] = (224, 224),
    source_size: Tuple[int, int] = (640, 640),
    output_folder: Union[str, Path] = None,
    use_reflective_padding: bool = True,
    preserve_aspect_ratio: bool = False,
    supported_formats: List[str] = None,
    quality: int = 95,
    dry_run: bool = False
) -> dict:
    """
    Robustly iterate through all images in a folder and resize those with exact source dimensions.
    
    Args:
        folder_path: Path to the folder containing images
        target_size: Target dimensions (width, height) for resizing
        source_size: Source dimensions (width, height) to filter for resizing
        output_folder: Output folder path. If None, overwrites original images
        use_reflective_padding: Whether to use reflective padding for better visual preservation
        preserve_aspect_ratio: Whether to preserve aspect ratio (will pad if necessary)
        supported_formats: List of supported image formats. If None, uses common formats
        quality: JPEG quality for saving (1-100)
        dry_run: If True, only reports what would be done without actual processing
    
    Returns:
        dict: Processing statistics including success count, errors, and processed files
    """
    
    if supported_formats is None:
        supported_formats = ['.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif', '.webp']
    
    folder_path = Path(folder_path)
    if not folder_path.exists():
        raise FileNotFoundError(f"Folder not found: {folder_path}")
    
    if output_folder is not None:
        output_folder = Path(output_folder)
        output_folder.mkdir(parents=True, exist_ok=True)
    
    # Statistics tracking
    stats = {
        'total_images': 0,
        'matching_size': 0,
        'processed_successfully': 0,
        'errors': 0,
        'error_details': [],
        'processed_files': []
    }
    
    logger = logging.getLogger(__name__)
    logger.info(f"Starting image processing in folder: {folder_path}")
    logger.info(f"Looking for images with size {source_size[0]}x{source_size[1]}")
    logger.info(f"Target size: {target_size[0]}x{target_size[1]}")
    logger.info(f"Dry run mode: {dry_run}")
    
    # Iterate through all files in the folder
    for file_path in folder_path.iterdir():
        if not file_path.is_file():
            continue
            
        # Check if file has supported image extension
        if file_path.suffix.lower() not in supported_formats:
            continue
            
        stats['total_images'] += 1
        
        try:
            # Open and check image dimensions
            with Image.open(file_path) as img:
                width, height = img.size
                
                # Check if image matches source dimensions
                if (width, height) != source_size:
                    continue
                    
                stats['matching_size'] += 1
                logger.info(f"Found matching image: {file_path.name} ({width}x{height})")
                
                if dry_run:
                    stats['processed_files'].append(str(file_path))
                    continue
                
                # Process the image
                processed_img = _resize_image_with_padding(
                    img, 
                    target_size, 
                    use_reflective_padding,
                    preserve_aspect_ratio
                )
                
                # Determine output path
                if output_folder is not None:
                    output_path = output_folder / file_path.name
                else:
                    output_path = file_path
                
                # Save the processed image
                _save_image_with_quality(processed_img, output_path, quality)
                
                stats['processed_successfully'] += 1
                stats['processed_files'].append(str(file_path))
                logger.info(f"Successfully processed: {file_path.name}")
                
        except Exception as e:
            stats['errors'] += 1
            error_msg = f"Error processing {file_path.name}: {str(e)}"
            stats['error_details'].append(error_msg)
            logger.error(error_msg)
    
    # Log final statistics
    logger.info(f"Processing complete!")
    logger.info(f"Total images found: {stats['total_images']}")
    logger.info(f"Images matching size criteria: {stats['matching_size']}")
    logger.info(f"Successfully processed: {stats['processed_successfully']}")
    logger.info(f"Errors encountered: {stats['errors']}")
    
    return stats


def _resize_image_with_padding(
    img: Image.Image,
    target_size: Tuple[int, int],
    use_reflective_padding: bool = True,
    preserve_aspect_ratio: bool = False
) -> Image.Image:
    """
    Resize image with optional reflective padding for better visual preservation.
    
    Args:
        img: PIL Image object
        target_size: Target dimensions (width, height)
        use_reflective_padding: Whether to use reflective padding
        preserve_aspect_ratio: Whether to preserve aspect ratio
    
    Returns:
        PIL Image object with target dimensions
    """
    
    if not use_reflective_padding and not preserve_aspect_ratio:
        # Simple resize - fastest but may distort image
        return img.resize(target_size, Image.Resampling.LANCZOS)
    
    if preserve_aspect_ratio:
        # Calculate scaling factor to fit within target size
        original_width, original_height = img.size
        target_width, target_height = target_size
        
        scale = min(target_width / original_width, target_height / original_height)
        new_width = int(original_width * scale)
        new_height = int(original_height * scale)
        
        # Resize with aspect ratio preserved
        resized_img = img.resize((new_width, new_height), Image.Resampling.LANCZOS)
        
        # Create new image with target size and paste resized image in center
        final_img = Image.new(img.mode, target_size, (0, 0, 0))
        paste_x = (target_width - new_width) // 2
        paste_y = (target_height - new_height) // 2
        final_img.paste(resized_img, (paste_x, paste_y))
        
        return final_img
    
    if use_reflective_padding:
        # Use reflective padding technique for better visual preservation
        # Convert PIL to numpy for padding operations
        img_array = np.array(img)
        
        # Calculate padding needed for each dimension
        original_height, original_width = img_array.shape[:2]
        target_width, target_height = target_size
        
        # For better quality, we'll first pad to a size that maintains good aspect ratio
        # then resize to target
        scale_factor = min(target_width / original_width, target_height / original_height)
        
        if scale_factor < 1.0:
            # If we need to downscale significantly, first apply reflective padding
            # to create a buffer zone, then resize
            
            # Calculate optimal intermediate size
            intermediate_size = max(target_width, target_height)
            pad_width = max(0, (intermediate_size - original_width) // 2)
            pad_height = max(0, (intermediate_size - original_height) // 2)
            
            if len(img_array.shape) == 3:  # Color image
                padded = np.pad(
                    img_array,
                    ((pad_height, pad_height), (pad_width, pad_width), (0, 0)),
                    mode='reflect'
                )
            else:  # Grayscale image
                padded = np.pad(
                    img_array,
                    ((pad_height, pad_height), (pad_width, pad_width)),
                    mode='reflect'
                )
            
            # Convert back to PIL and resize
            padded_img = Image.fromarray(padded)
            return padded_img.resize(target_size, Image.Resampling.LANCZOS)
        else:
            # If upscaling, just resize directly with high-quality resampling
            return img.resize(target_size, Image.Resampling.LANCZOS)
    
    # Fallback to simple resize
    return img.resize(target_size, Image.Resampling.LANCZOS)


def _save_image_with_quality(img: Image.Image, output_path: Path, quality: int):
    """
    Save image with appropriate quality settings based on format.
    
    Args:
        img: PIL Image object
        output_path: Path to save the image
        quality: Quality setting for JPEG (1-100)
    """
    
    # Ensure the output directory exists
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    # Determine save parameters based on file format
    save_kwargs = {}
    
    if output_path.suffix.lower() in ['.jpg', '.jpeg']:
        save_kwargs['quality'] = quality
        save_kwargs['optimize'] = True
        # Convert RGBA to RGB for JPEG
        if img.mode in ('RGBA', 'LA', 'P'):
            rgb_img = Image.new('RGB', img.size, (255, 255, 255))
            if img.mode == 'P':
                img = img.convert('RGBA')
            rgb_img.paste(img, mask=img.split()[-1] if img.mode in ('RGBA', 'LA') else None)
            img = rgb_img
    elif output_path.suffix.lower() == '.png':
        save_kwargs['optimize'] = True
        # PNG supports transparency, no conversion needed
    elif output_path.suffix.lower() in ['.tiff', '.tif']:
        save_kwargs['compression'] = 'lzw'
    
    img.save(output_path, **save_kwargs)


# Example usage function
def batch_resize_640_to_224(
    input_folder: Union[str, Path],
    output_folder: Union[str, Path] = None,
    dry_run: bool = False
) -> dict:
    """
    Convenience function to resize all 640x640 images to 224x224 in a folder.
    
    Args:
        input_folder: Path to folder containing images
        output_folder: Output folder. If None, overwrites original images
        dry_run: If True, only reports what would be done
    
    Returns:
        dict: Processing statistics
    """
    return resize_images_in_folder(
        folder_path=input_folder,
        target_size=(224, 224),
        source_size=(640, 640),
        output_folder=output_folder,
        use_reflective_padding=True,
        preserve_aspect_ratio=False,
        dry_run=dry_run
    )
