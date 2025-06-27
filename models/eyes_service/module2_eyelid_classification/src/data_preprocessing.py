"""
Data preprocessing pipeline for eyelid classification
"""

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as transforms
import albumentations as A
from albumentations.pytorch import ToTensorV2
from pathlib import Path
import pandas as pd
from PIL import Image
import logging

class EyelidDataset(Dataset):
    """Custom dataset for eyelid classification"""
    
    def __init__(self, data_path, transform=None, class_to_idx=None):
        self.data_path = Path(data_path)
        self.transform = transform
        
        # Define class mapping
        if class_to_idx is None:
            self.class_to_idx = {'single': 0, 'double': 1}
        else:
            self.class_to_idx = class_to_idx
        
        self.idx_to_class = {v: k for k, v in self.class_to_idx.items()}
        
        # Collect all image paths and labels
        self.samples = []
        self._load_samples()
        
        logging.info(f"Loaded {len(self.samples)} samples from {data_path}")
        logging.info(f"Class distribution: {self._get_class_distribution()}")
    
    def _load_samples(self):
        """Load all image paths and corresponding labels"""
        for class_name in self.class_to_idx.keys():
            class_path = self.data_path / class_name
            if not class_path.exists():
                logging.warning(f"Class directory {class_path} not found")
                continue
            
            # Get all image files
            image_extensions = ['*.jpg', '*.jpeg', '*.png', '*.bmp']
            for ext in image_extensions:
                for img_path in class_path.glob(ext):
                    self.samples.append((img_path, self.class_to_idx[class_name]))
    
    def _get_class_distribution(self):
        """Get class distribution for logging"""
        from collections import Counter
        labels = [label for _, label in self.samples]
        return Counter(labels)
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        img_path, label = self.samples[idx]
        
        # Load image
        try:
            # Use PIL for better compatibility
            image = Image.open(img_path).convert('RGB')
            image = np.array(image)
        except Exception as e:
            logging.error(f"Error loading image {img_path}: {e}")
            # Return a dummy image
            image = np.zeros((224, 224, 3), dtype=np.uint8)
        
        # Apply transforms
        if self.transform:
            if isinstance(self.transform, A.Compose):
                # Albumentations transform
                transformed = self.transform(image=image)
                image = transformed['image']
            else:
                # Torchvision transform
                image = self.transform(image)
        
        return image, label

class EyelidPreprocessor:
    """Preprocessing pipeline for eyelid classification"""
    
    def __init__(self, img_size=224, mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]):
        self.img_size = img_size
        self.mean = mean
        self.std = std
    
    def get_train_transforms(self):
        """Get training transforms with augmentation"""
        return A.Compose([
            A.Resize(self.img_size, self.img_size),
            A.HorizontalFlip(p=0.5),
            A.Rotate(limit=15, p=0.3),
            A.RandomBrightnessContrast(
                brightness_limit=0.2,
                contrast_limit=0.2,
                p=0.3
            ),
            A.OneOf([
                A.GaussNoise(var_limit=(10.0, 50.0), p=0.5),
                A.GaussianBlur(blur_limit=3, p=0.5),
            ], p=0.2),
            A.ShiftScaleRotate(
                shift_limit=0.1,
                scale_limit=0.1,
                rotate_limit=15,
                p=0.3
            ),
            A.Normalize(mean=self.mean, std=self.std),
            ToTensorV2()
        ])
    
    def get_val_transforms(self):
        """Get validation/test transforms without augmentation"""
        return A.Compose([
            A.Resize(self.img_size, self.img_size),
            A.Normalize(mean=self.mean, std=self.std),
            ToTensorV2()
        ])
    
    def get_inference_transforms(self):
        """Get inference transforms for production use"""
        return A.Compose([
            A.Resize(self.img_size, self.img_size),
            A.Normalize(mean=self.mean, std=self.std),
            ToTensorV2()
        ])

class DataManager:
    """Manage data loading and preprocessing"""
    
    def __init__(self, data_root="data", batch_size=32, img_size=224, num_workers=0):
        self.data_root = Path(data_root)
        self.batch_size = batch_size
        self.img_size = img_size
        self.num_workers = num_workers
        
        # Initialize preprocessor
        self.preprocessor = EyelidPreprocessor(img_size=img_size)
        
        # Class mapping
        self.class_to_idx = {'single': 0, 'double': 1}
        self.idx_to_class = {v: k for k, v in self.class_to_idx.items()}
        
        logging.info(f"DataManager initialized with batch_size={batch_size}, img_size={img_size}")
    
    def get_datasets(self):
        """Get train, validation, and test datasets"""
        datasets = {}
        
        # Training dataset
        train_path = self.data_root / "train"
        if train_path.exists():
            datasets['train'] = EyelidDataset(
                train_path,
                transform=self.preprocessor.get_train_transforms(),
                class_to_idx=self.class_to_idx
            )
        
        # Validation dataset
        val_path = self.data_root / "valid"
        if val_path.exists():
            datasets['val'] = EyelidDataset(
                val_path,
                transform=self.preprocessor.get_val_transforms(),
                class_to_idx=self.class_to_idx
            )
        
        # Test dataset
        test_path = self.data_root / "test"
        if test_path.exists():
            datasets['test'] = EyelidDataset(
                test_path,
                transform=self.preprocessor.get_val_transforms(),
                class_to_idx=self.class_to_idx
            )
        
        return datasets
    
    def get_dataloaders(self, datasets=None):
        """Get data loaders for training"""
        if datasets is None:
            datasets = self.get_datasets()
        
        dataloaders = {}
        
        # Training loader with shuffling
        if 'train' in datasets:
            dataloaders['train'] = DataLoader(
                datasets['train'],
                batch_size=self.batch_size,
                shuffle=True,
                num_workers=self.num_workers,
                pin_memory=torch.cuda.is_available(),
                drop_last=True
            )
        
        # Validation loader
        if 'val' in datasets:
            dataloaders['val'] = DataLoader(
                datasets['val'],
                batch_size=self.batch_size,
                shuffle=False,
                num_workers=self.num_workers,
                pin_memory=torch.cuda.is_available()
            )
        
        # Test loader
        if 'test' in datasets:
            dataloaders['test'] = DataLoader(
                datasets['test'],
                batch_size=self.batch_size,
                shuffle=False,
                num_workers=self.num_workers,
                pin_memory=torch.cuda.is_available()
            )
        
        return dataloaders
    
    def get_class_weights(self):
        """Calculate class weights for imbalanced datasets"""
        datasets = self.get_datasets()
        if 'train' not in datasets:
            return None
        
        train_dataset = datasets['train']
        
        # Count samples per class
        class_counts = {}
        for _, label in train_dataset.samples:
            class_name = self.idx_to_class[label]
            class_counts[class_name] = class_counts.get(class_name, 0) + 1
        
        # Calculate weights (inverse frequency)
        total_samples = sum(class_counts.values())
        class_weights = {}
        for class_name, count in class_counts.items():
            weight = total_samples / (len(class_counts) * count)
            class_weights[class_name] = weight
        
        # Convert to tensor
        weights = torch.tensor([class_weights[self.idx_to_class[i]] for i in range(len(self.idx_to_class))])
        
        logging.info(f"Class weights: {class_weights}")
        return weights
