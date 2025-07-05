"""
Data Preparation Script for Eyelid Classification

This script helps prepare and organize your dataset for training.
Expected structure:

data/
├── train/
│   ├── single/     # Class 0: Single eyelid images
│   └── double/     # Class 1: Double eyelid images
├── val/
│   ├── single/
│   └── double/
└── test/
    ├── single/
    └── double/
"""

import os
import shutil
from pathlib import Path
import argparse
from collections import Counter
import random

def check_data_structure(data_dir: str):
    """Check if the data directory has the correct structure."""
    data_path = Path(data_dir)
    
    print(f"Checking data structure in: {data_path}")
    print("="*50)
    
    required_structure = {
        "train": ["single", "double"],
        "val": ["single", "double"], 
        "test": ["single", "double"]
    }
    
    # Also check for alternative naming
    alternative_structure = {
        "train": ["single-lid", "double-lid"],
        "valid": ["single-lid", "double-lid"],
        "test": ["single-lid", "double-lid"]
    }
    
    issues = []
    stats = {}
    
    for split, classes in required_structure.items():
        split_path = data_path / split
        alt_split_path = data_path / "valid" if split == "val" else split_path
        
        if split_path.exists():
            print(f"✓ Found {split}/ directory")
            stats[split] = {}
            
            for class_name in classes:
                class_path = split_path / class_name
                alt_class_path = split_path / f"{class_name}-lid"
                
                if class_path.exists():
                    image_count = len(list(class_path.glob("*.jpg")) + 
                                    list(class_path.glob("*.jpeg")) + 
                                    list(class_path.glob("*.png")))
                    stats[split][class_name] = image_count
                    print(f"  ✓ {class_name}/: {image_count} images")
                    
                elif alt_class_path.exists():
                    image_count = len(list(alt_class_path.glob("*.jpg")) + 
                                    list(alt_class_path.glob("*.jpeg")) + 
                                    list(alt_class_path.glob("*.png")))
                    stats[split][class_name] = image_count
                    print(f"  ⚠ Found {class_name}-lid/ instead of {class_name}/: {image_count} images")
                    issues.append(f"Rename {alt_class_path} to {class_path}")
                    
                else:
                    stats[split][class_name] = 0
                    print(f"  ✗ Missing {class_name}/ directory")
                    issues.append(f"Create {class_path} directory")
                    
        elif alt_split_path.exists() and split == "val":
            print(f"⚠ Found valid/ instead of val/")
            issues.append(f"Rename {alt_split_path} to {split_path}")
            
        else:
            print(f"✗ Missing {split}/ directory")
            issues.append(f"Create {split_path} directory")
    
    print("\n" + "="*50)
    print("DATASET STATISTICS")
    print("="*50)
    
    total_images = 0
    for split, classes in stats.items():
        split_total = sum(classes.values())
        total_images += split_total
        print(f"{split.upper()}:")
        for class_name, count in classes.items():
            print(f"  {class_name}: {count:,} images")
        print(f"  Total: {split_total:,} images")
        print()
    
    print(f"TOTAL DATASET: {total_images:,} images")
    
    if issues:
        print("\n" + "="*50)
        print("ISSUES TO FIX")
        print("="*50)
        for issue in issues:
            print(f"- {issue}")
    else:
        print("\n✅ Data structure is correct!")
    
    return len(issues) == 0, stats

def rename_directories(data_dir: str, dry_run: bool = True):
    """Rename directories to match expected structure."""
    data_path = Path(data_dir)
    
    print(f"{'[DRY RUN] ' if dry_run else ''}Renaming directories...")
    
    # Rename valid to val
    valid_path = data_path / "valid"
    val_path = data_path / "val"
    if valid_path.exists() and not val_path.exists():
        print(f"{'[DRY RUN] ' if dry_run else ''}Renaming {valid_path} -> {val_path}")
        if not dry_run:
            valid_path.rename(val_path)
    
    # Rename class directories
    for split in ["train", "val", "test"]:
        split_path = data_path / split
        if split_path.exists():
            for old_name, new_name in [("single-lid", "single"), ("double-lid", "double")]:
                old_class_path = split_path / old_name
                new_class_path = split_path / new_name
                
                if old_class_path.exists() and not new_class_path.exists():
                    print(f"{'[DRY RUN] ' if dry_run else ''}Renaming {old_class_path} -> {new_class_path}")
                    if not dry_run:
                        old_class_path.rename(new_class_path)

def create_sample_data(data_dir: str, num_samples: int = 10):
    """Create sample data structure for testing."""
    data_path = Path(data_dir)
    data_path.mkdir(exist_ok=True)
    
    print(f"Creating sample data structure with {num_samples} samples per class...")
    
    # Create directory structure
    for split in ["train", "val", "test"]:
        for class_name in ["single", "double"]:
            class_path = data_path / split / class_name
            class_path.mkdir(parents=True, exist_ok=True)
            
            # Create placeholder image files
            split_samples = num_samples if split == "train" else max(2, num_samples // 5)
            for i in range(split_samples):
                placeholder_file = class_path / f"{class_name}_{i:03d}.jpg"
                if not placeholder_file.exists():
                    placeholder_file.touch()
    
    print("Sample data structure created!")
    print("Replace placeholder files with actual images before training.")

def main():
    parser = argparse.ArgumentParser(description="Prepare data for eyelid classification")
    parser.add_argument("--data-dir", type=str, default="data", 
                       help="Path to data directory")
    parser.add_argument("--check", action="store_true",
                       help="Check data structure")
    parser.add_argument("--rename", action="store_true",
                       help="Rename directories to match expected structure")
    parser.add_argument("--create-sample", action="store_true",
                       help="Create sample data structure")
    parser.add_argument("--num-samples", type=int, default=10,
                       help="Number of sample files per class (for --create-sample)")
    parser.add_argument("--dry-run", action="store_true",
                       help="Show what would be done without making changes")
    
    args = parser.parse_args()
    
    if args.create_sample:
        create_sample_data(args.data_dir, args.num_samples)
        
    if args.check:
        is_correct, stats = check_data_structure(args.data_dir)
        if not is_correct:
            print("\n💡 Run with --rename to fix directory naming issues")
            
    if args.rename:
        rename_directories(args.data_dir, dry_run=args.dry_run)
        if not args.dry_run:
            print("\n✅ Directories renamed! Run --check to verify.")

if __name__ == "__main__":
    main()
