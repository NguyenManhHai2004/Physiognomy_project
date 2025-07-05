# Eyelid Classification Training Pipeline

This README provides comprehensive guidance for training the eyelid classification model using state-of-the-art deep learning techniques and cloud infrastructure.

## Overview

The training pipeline implements a production-ready system for developing robust eyelid classification models with:

1. **Data Preparation** - Automated dataset organization and validation
2. **Model Training** - EfficientNet-B1 based architecture with advanced training techniques  
3. **Cloud Training** - Modal cloud platform with A100 GPU support
4. **Evaluation** - Comprehensive model assessment with metrics and visualizations
5. **Export & Deployment** - Model packaging for inference integration

## Architecture

The pipeline uses:
- **Backbone**: EfficientNet-B1 (optimal balance of accuracy and efficiency)
- **Classification**: Binary classification with BCEWithLogitsLoss
- **Optimization**: AdamW with cosine annealing and warmup
- **Augmentation**: Albumentations for robust data augmentation
- **Infrastructure**: Modal cloud with A100 GPUs for training, T4 for inference

## Prerequisites

1. **Environment**: Python 3.10+ with the feng_shui virtual environment
2. **Cloud Platform**: Modal account and CLI setup
3. **Dependencies**: All packages in requirements.txt
4. **Data**: Properly organized dataset (see Data Preparation section)

## Setup Instructions

1. **Activate Environment**:
   ```powershell
   .\feng_shui_env\Scripts\Activate.ps1
   ```

2. **Install Dependencies**:
   ```powershell
   pip install -r requirements.txt
   ```

3. **Configure Modal** (first time only):
   ```powershell
   pip install modal
   modal token new
   ```

4. **Verify Setup**:
   ```powershell
   python prepare_data.py --check-structure
   ```

## Data Preparation

### Expected Data Structure

The pipeline expects data organized as follows:

```
data/
├── train/
│   ├── single/     # Single eyelid images
│   └── double/     # Double eyelid images  
├── val/
│   ├── single/
│   └── double/
└── test/
    ├── single/
    └── double/
```

### Preparing Your Dataset

1. **Check Current Structure**:
   ```powershell
   python prepare_data.py --check-structure --data-dir data
   ```

2. **Create Sample Structure** (for testing):
   ```powershell
   python prepare_data.py --create-sample
   ```

3. **Auto-split Dataset** (if you have unsplit data):
   ```powershell
   python prepare_data.py --auto-split --source-dir raw_data --output-dir data
   ```

4. **Validate Dataset**:
   ```powershell
   python prepare_data.py --validate --data-dir data
   ```

## Training Options

### 1. Local Training (for development/testing)

```powershell
python launch_training.py --local
```

**Requirements**: Local GPU with sufficient VRAM (8GB+ recommended)

### 2. Cloud Training (recommended for production)

```powershell
python launch_training.py --modal
```

**Features**: 
- A100 GPU access
- Automatic scaling
- Persistent model storage
- WandB integration

### 3. Custom Training Configuration

```powershell
python train.py --data-dir data --max-epochs 100 --batch-size 32 --learning-rate 1e-3
```

## Advanced Training Features

### Configuration Management

All training parameters are managed through `configs/config.py`:

- **ModelConfig**: Architecture settings (backbone, dropout, etc.)
- **TrainingConfig**: Optimization parameters (learning rate, epochs, etc.)  
- **DataConfig**: Dataset configuration (batch size, augmentation, etc.)
- **ModalConfig**: Cloud deployment settings

### Model Architecture Options

```python
# EfficientNet variants supported:
model_config.backbone = "efficientnet_b0"  # Fastest
model_config.backbone = "efficientnet_b1"  # Balanced (default)
model_config.backbone = "efficientnet_b2"  # Most accurate
```

### Training Strategies

1. **Class Balancing**: Automatic class weight calculation for imbalanced datasets
2. **Mixed Precision**: 16-bit training for faster computation
3. **Gradient Clipping**: Prevents gradient explosion
4. **Early Stopping**: Prevents overfitting with patience-based stopping
5. **Learning Rate Scheduling**: Cosine annealing with warmup

## Cloud Training with Modal

### Basic Cloud Training

```powershell
# Train with default settings
modal run modal_app.py::train_model

# Train with custom parameters  
modal run modal_app.py::train_model --max-epochs 50 --learning-rate 2e-3
```

### Advanced Cloud Features

```powershell
# Training with WandB logging
modal run modal_app.py::train_model --wandb-project my-eyelid-project --run-name experiment-1

# Custom backbone selection
modal run modal_app.py::train_model --backbone efficientnet_b2

# Enable class weighting for imbalanced data
modal run modal_app.py::train_model --use-class-weights
```

## Model Evaluation

### Comprehensive Evaluation

```powershell
python evaluate.py --model-path checkpoints/best_model.ckpt --data-dir data
```

**Outputs**:
- Classification metrics (precision, recall, F1, AUC)
- Confusion matrix visualization
- ROC and PR curves
- Per-class performance analysis
- Model predictions on test set

### Quick Evaluation

```powershell
# Evaluate using Modal cloud
modal run modal_app.py::evaluate_model --model-path /data/checkpoints/eyelid_classifier_best.ckpt
```

## Model Export and Integration

### Export Trained Model

```powershell
python export_model.py --checkpoint checkpoints/best_model.ckpt --output saved_models/
```

**Export Formats**:
- PyTorch Lightning checkpoint (.ckpt)
- TorchScript (.pt) 
- ONNX (.onnx) for cross-platform deployment

### Download from Cloud

```powershell
python download_model.py --model-name eyelid_classifier_best --output-dir ./models/
```

## Integration with Main Pipeline

The trained model integrates with the main feng_shui application through:

1. **Direct Integration**: `models/eyesshape.py` uses the trained model
2. **Service Integration**: `run_inference.py` provides API endpoints
3. **Ensemble Methods**: Multiple models combined for robust predictions

### Usage in Main Application

```python
from models.eyes_service.module2_eyelid_classification.inference import get_overall_eyelid_classification

# Get eyelid classification from face image
result = get_overall_eyelid_classification("path/to/face_image.jpg")
print(f"Overall Classification: {result['overall_classification']}")
```

## Performance Optimization

### Training Optimization

- **Batch Size**: Increase for faster training (limited by GPU memory)
- **Mixed Precision**: Use 16-bit training (enabled by default)
- **Num Workers**: Increase for faster data loading (default: 4)
- **Gradient Accumulation**: For effectively larger batch sizes

### Inference Optimization

- **Model Compilation**: PyTorch 2.0 compilation (enabled by default)
- **TensorRT**: For NVIDIA GPU deployment
- **ONNX Runtime**: For CPU-optimized inference

## Troubleshooting

### Common Issues

1. **Modal Authentication Failed**:
   ```powershell
   modal token new
   ```

2. **CUDA Out of Memory**:
   - Reduce batch size in `configs/config.py`
   - Use gradient accumulation instead

3. **Data Loading Errors**:
   ```powershell
   python prepare_data.py --validate --data-dir data
   ```

4. **WandB Login Issues**:
   ```powershell
   wandb login
   ```

### Performance Issues

- **Slow Training**: Check GPU utilization, increase batch size
- **Poor Convergence**: Adjust learning rate, check data quality
- **Overfitting**: Increase dropout, reduce model complexity

### Data Issues

- **Imbalanced Classes**: Enable class weighting
- **Poor Image Quality**: Review data preparation pipeline
- **Insufficient Data**: Consider data augmentation or transfer learning

## Best Practices

### Data Quality
- Ensure consistent image quality and resolution
- Balance classes or use appropriate weighting
- Validate data splits for no data leakage

### Training
- Start with default hyperparameters
- Use early stopping to prevent overfitting
- Monitor both training and validation metrics
- Save regular checkpoints

### Evaluation  
- Always evaluate on held-out test set
- Use multiple metrics (F1, precision, recall, AUC)
- Analyze failure cases and edge conditions
- Test on diverse datasets when possible

### Deployment
- Export models in appropriate format for target platform
- Test inference pipeline end-to-end
- Monitor model performance in production
- Plan for model updates and retraining

## Advanced Usage

### Custom Model Architecture

```python
# Modify configs/config.py for custom settings
model_config = ModelConfig(
    backbone="efficientnet_b2",
    dropout_rate=0.4,
    freeze_backbone=False
)
```

### Advanced Augmentation

```python
# Modify data augmentation in src/data_module.py
augmentation_config = AugmentationConfig(
    horizontal_flip_prob=0.5,
    brightness_contrast_prob=0.3,
    rotation_prob=0.3
)
```

### Ensemble Training

```python
# Train multiple models for ensemble
for seed in [42, 123, 456]:
    modal run modal_app.py::train_model --run-name f"model_{seed}" --seed {seed}
```

## Integration with Inference Pipeline

To use the trained model for inference:

```python
```python
from models.eyes_service.module2_eyelid_classification.inference import get_overall_eyelid_classification

# Get robust eyelid classification using ensemble methods
result = get_overall_eyelid_classification("path/to/face_image.jpg")

print(f"Overall Classification: {result['overall_classification']}")
print(f"Confidence: {result['confidence']:.2f}")
print(f"Algorithm Used: {result['algorithm']}")
```

The trained models integrate seamlessly with the advanced inference pipeline that includes:
- Multiple ensemble algorithms (confidence-weighted, majority vote, probability ensemble)
- Eye detection and cropping with quality assessment
- Robust consensus logic for reliable predictions
- JSON API for easy integration

For detailed inference usage and algorithms, see `OVERALL_CLASSIFICATION_GUIDE.md`.

## Files Reference

### Core Training Files
- `train.py` - Main training script with PyTorch Lightning
- `modal_app.py` - Modal cloud deployment and training functions
- `launch_training.py` - Training launcher with environment setup
- `prepare_data.py` - Dataset preparation and validation utilities
- `evaluate.py` - Comprehensive model evaluation script
- `export_model.py` - Model export in multiple formats
- `download_model.py` - Cloud model download utilities

### Configuration and Architecture
- `configs/config.py` - All configuration classes and parameters
- `src/model.py` - EfficientNet-based model architecture
- `src/data_module.py` - PyTorch Lightning data module
- `src/utils.py` - Training utilities and helper functions

### Inference Integration
- `inference.py` - Robust inference pipeline with ensemble methods
- `utils/eye_cropper.py` - Advanced eye detection and cropping
- `run_inference.py` - Main inference entrypoint

### Documentation
- `README.md` - Module overview and usage guide
- `TRAINING_README.md` - This comprehensive training guide
- `OVERALL_CLASSIFICATION_GUIDE.md` - Detailed algorithm documentation
