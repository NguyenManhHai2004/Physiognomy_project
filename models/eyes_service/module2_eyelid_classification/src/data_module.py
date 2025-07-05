"""
DataModule for Eye Crops Classification

This module implements a PyTorch Lightning DataModule for loading and preprocessing
eye crop images for eyelid classification. Features include:
- Support for folder and CSV data sources
- Albumentations transforms for robust augmentation
- WeightedRandomSampler for class balancing
- Train/val/test splits with stratification
"""

import os
import pandas as pd
import numpy as np
from pathlib import Path
from typing import Optional, Tuple, Dict, Any, List, Union
import logging

import torch
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
import pytorch_lightning as pl
from PIL import Image
import albumentations as A
from albumentations.pytorch import ToTensorV2
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight

from configs.config import DataConfig

logger = logging.getLogger(__name__)


class EyeCropDataset(Dataset):
    """
    Dataset class for eye crop images.
    
    Supports loading from:
    1. Folder structure: data_dir/class_name/image.jpg
    2. CSV file with image_path and label columns
    """
    
    def __init__(
        self,
        data_paths: List[str],
        labels: List[int],
        transform: Optional[A.Compose] = None,
        class_names: Optional[List[str]] = None
    ):
        """
        Initialize dataset.
        
        Args:
            data_paths: List of image file paths
            labels: List of corresponding labels (0 or 1)
            transform: Albumentations transform pipeline
            class_names: List of class names for logging
        """
        self.data_paths = data_paths
        self.labels = labels
        self.transform = transform
        self.class_names = class_names or ['single-lid', 'double-lid']
        
        logger.info(f"Created dataset with {len(self.data_paths)} samples")
        self._log_class_distribution()
    
    def _log_class_distribution(self):
        """Log class distribution for monitoring."""
        unique, counts = np.unique(self.labels, return_counts=True)
        for class_idx, count in zip(unique, counts):
            class_name = self.class_names[class_idx] if class_idx < len(self.class_names) else f"class_{class_idx}"
            logger.info(f"  {class_name}: {count} samples ({count/len(self.labels)*100:.1f}%)")
    
    def __len__(self) -> int:
        return len(self.data_paths)
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        """Get a single sample."""
        try:
            # Load image
            image_path = self.data_paths[idx]
            image = Image.open(image_path).convert('RGB')
            image_np = np.array(image)
            
            # Apply transforms
            if self.transform:
                transformed = self.transform(image=image_np)
                image_np = transformed['image']
            
            label = self.labels[idx]
            
            return image_np, label
            
        except Exception as e:
            logger.error(f"Error loading image {self.data_paths[idx]}: {str(e)}")
            # Return a dummy sample to prevent crash
            dummy_image = torch.zeros(3, 224, 224)
            return dummy_image, 0


class EyeCropDataModule(pl.LightningDataModule):
    """
    Lightning DataModule for eye crop classification.
    
    Features:
    - Automatic data loading from folder or CSV
    - Stratified train/val/test splits
    - Comprehensive augmentations with albumentations
    - Class balancing with WeightedRandomSampler
    - Configurable batch size and workers
    """
    
    def __init__(self, config: DataConfig):
        super().__init__()
        self.config = config
        self.class_names = ['single-lid', 'double-lid']
        self.class_weights = None
        
        # Data containers
        self.train_dataset = None
        self.val_dataset = None
        self.test_dataset = None
        
        # Transforms
        self.train_transforms = None
        self.val_transforms = None
        
        logger.info("Initialized EyeCropDataModule")
    
    def setup(self, stage: Optional[str] = None):
        """Set up the data module."""
        if stage == "fit" or stage is None:
            self._prepare_data()
            self._setup_transforms()
            self._create_datasets()
            self._calculate_class_weights()
    
    def _prepare_data(self):
        """Prepare and load data from source."""
        data_dir = Path(self.config.data_dir)
        
        if not data_dir.exists():
            raise FileNotFoundError(f"Data directory not found: {data_dir}")
        
        # Try to load from CSV first, then fall back to folder structure
        csv_file = data_dir / "labels.csv"
        if csv_file.exists():
            self._load_from_csv(csv_file)
        else:
            self._load_from_folders(data_dir)
    
    def _load_from_csv(self, csv_file: Path):
        """Load data from CSV file."""
        logger.info(f"Loading data from CSV: {csv_file}")
        
        df = pd.read_csv(csv_file)
        required_columns = ['image_path', 'label']
        
        if not all(col in df.columns for col in required_columns):
            raise ValueError(f"CSV must contain columns: {required_columns}")
        
        # Convert relative paths to absolute
        data_dir = csv_file.parent
        df['image_path'] = df['image_path'].apply(lambda x: str(data_dir / x) if not os.path.isabs(x) else x)
        
        # Filter existing files
        df = df[df['image_path'].apply(os.path.exists)]
        
        if len(df) == 0:
            raise ValueError("No valid images found in CSV")
        
        self.all_paths = df['image_path'].tolist()
        self.all_labels = df['label'].tolist()
        
        logger.info(f"Loaded {len(self.all_paths)} samples from CSV")
    
    def _load_from_folders(self, data_dir: Path):
        """Load data from folder structure."""
        logger.info(f"Loading data from folders: {data_dir}")
        
        self.all_paths = []
        self.all_labels = []
        
        # Look for class folders
        class_folders = [d for d in data_dir.iterdir() if d.is_dir()]
        
        if len(class_folders) == 0:
            raise ValueError(f"No class folders found in {data_dir}")
        
        # Map folder names to class indices
        class_to_idx = {}
        for class_name in self.class_names:
            for folder in class_folders:
                if class_name.lower() in folder.name.lower():
                    class_to_idx[folder.name] = self.class_names.index(class_name)
                    break
        
        # If no mapping found, use alphabetical order
        if not class_to_idx:
            sorted_folders = sorted([f.name for f in class_folders])
            class_to_idx = {name: idx for idx, name in enumerate(sorted_folders[:2])}
            logger.warning(f"Using alphabetical mapping: {class_to_idx}")
        
        # Load images from each class folder
        image_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff'}
        
        for folder in class_folders:
            if folder.name not in class_to_idx:
                continue
                
            class_idx = class_to_idx[folder.name]
            
            for img_file in folder.rglob("*"):
                if img_file.suffix.lower() in image_extensions:
                    self.all_paths.append(str(img_file))
                    self.all_labels.append(class_idx)
        
        if len(self.all_paths) == 0:
            raise ValueError(f"No images found in {data_dir}")
        
        logger.info(f"Loaded {len(self.all_paths)} samples from folders")
        logger.info(f"Class mapping: {class_to_idx}")
    
    def _setup_transforms(self):
        """Set up augmentation transforms using albumentations."""
        
        # Training transforms with heavy augmentation
        self.train_transforms = A.Compose([
            A.Resize(height=self.config.image_size, width=self.config.image_size),
            A.HorizontalFlip(p=0.5),
            A.RandomBrightnessContrast(
                brightness_limit=0.2,
                contrast_limit=0.2,
                p=0.3
            ),
            A.OneOf([
                A.GaussianBlur(blur_limit=3, p=0.5),
                A.MotionBlur(blur_limit=3, p=0.5),
            ], p=0.2),
            A.Affine(
                translate_percent={'x': (-0.05, 0.05), 'y': (-0.05, 0.05)},
                scale=(0.95, 1.05),
                rotate=(-10, 10),
                p=0.3
            ),
            A.OneOf([
                A.OpticalDistortion(p=0.3),
                A.GridDistortion(p=0.3),
                A.ElasticTransform(alpha=1, sigma=50, p=0.3),
            ], p=0.2),
            A.GaussNoise(noise_scale_factor=0.1, p=0.1),
            A.CoarseDropout(
                num_holes_range=(1, 1),
                hole_height_range=(8, 16),
                hole_width_range=(8, 16),
                fill_value=0,
                p=0.1
            ),
            A.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            ),
            ToTensorV2()
        ])
        
        # Validation/test transforms (no augmentation)
        self.val_transforms = A.Compose([
            A.Resize(height=self.config.image_size, width=self.config.image_size),
            A.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            ),
            ToTensorV2()
        ])
        
        logger.info("Set up augmentation transforms")
    
    def _create_datasets(self):
        """Create train/val/test datasets with stratified splits."""
        # Stratified split
        train_paths, temp_paths, train_labels, temp_labels = train_test_split(
            self.all_paths, 
            self.all_labels,
            test_size=1 - self.config.train_split,
            random_state=42,
            stratify=self.all_labels
        )
        
        # Split temp into val and test
        val_ratio = self.config.val_split / (self.config.val_split + self.config.test_split)
        val_paths, test_paths, val_labels, test_labels = train_test_split(
            temp_paths,
            temp_labels,
            test_size=1 - val_ratio,
            random_state=42,
            stratify=temp_labels
        )
        
        # Create datasets
        self.train_dataset = EyeCropDataset(
            train_paths, train_labels, self.train_transforms, self.class_names
        )
        self.val_dataset = EyeCropDataset(
            val_paths, val_labels, self.val_transforms, self.class_names
        )
        self.test_dataset = EyeCropDataset(
            test_paths, test_labels, self.val_transforms, self.class_names
        )
        
        logger.info(f"Created datasets: Train={len(self.train_dataset)}, "
                   f"Val={len(self.val_dataset)}, Test={len(self.test_dataset)}")
    
    def _calculate_class_weights(self):
        """Calculate class weights for handling imbalanced datasets."""
        if self.train_dataset is None:
            return
            
        labels = np.array(self.train_dataset.labels)
        classes = np.unique(labels)
        
        # Compute class weights
        weights = compute_class_weight(
            class_weight='balanced',
            classes=classes,
            y=labels
        )
        
        self.class_weights = torch.tensor(weights, dtype=torch.float32)
        
        logger.info(f"Calculated class weights: {self.class_weights}")
    
    def get_weighted_sampler(self):
        """Get weighted sampler for balanced training."""
        if self.train_dataset is None:
            return None
            
        labels = np.array(self.train_dataset.labels)
        class_counts = np.bincount(labels)
        
        # Calculate sample weights
        sample_weights = np.zeros(len(labels))
        for i, label in enumerate(labels):
            sample_weights[i] = 1.0 / class_counts[label]
            
        return WeightedRandomSampler(
            weights=sample_weights,
            num_samples=len(sample_weights),
            replacement=True
        )
    
    def get_class_weights(self) -> Optional[torch.Tensor]:
        """Get class weights for loss function."""
        return self.class_weights
    
    def get_data_stats(self) -> Dict[str, Any]:
        """Get dataset statistics for logging."""
        if self.train_dataset is None:
            return {}
            
        stats = {
            'train_size': len(self.train_dataset),
            'val_size': len(self.val_dataset),
            'test_size': len(self.test_dataset),
            'num_classes': len(self.class_names),
            'class_names': self.class_names,
            'class_weights': self.class_weights.tolist() if self.class_weights is not None else None
        }
        
        return stats
    
    def train_dataloader(self) -> DataLoader:
        """Create training dataloader with weighted sampling and CUDA optimizations."""
        sampler = self.get_weighted_sampler()
        
        return DataLoader(
            self.train_dataset,
            batch_size=self.config.batch_size,
            sampler=sampler,
            num_workers=self.config.num_workers,
            pin_memory=True,  # For faster GPU transfer
            persistent_workers=True,  # Keep workers alive between epochs
            drop_last=True,  # For consistent batch sizes
            prefetch_factor=2  # Prefetch batches for speed
        )
    
    def val_dataloader(self) -> DataLoader:
        """Create validation dataloader with CUDA optimizations."""
        return DataLoader(
            self.val_dataset,
            batch_size=self.config.batch_size,
            shuffle=False,
            num_workers=self.config.num_workers,
            pin_memory=True,
            persistent_workers=True,
            drop_last=False,
            prefetch_factor=2
        )
    
    def test_dataloader(self) -> DataLoader:
        """Create test dataloader with CUDA optimizations."""
        return DataLoader(
            self.test_dataset,
            batch_size=self.config.batch_size,
            shuffle=False,
            num_workers=self.config.num_workers,
            pin_memory=True,
            persistent_workers=True,
            drop_last=False,
            prefetch_factor=2
        )


# Export main classes\n__all__ = ['EyeCropDataset', 'EyeCropDataModule']
