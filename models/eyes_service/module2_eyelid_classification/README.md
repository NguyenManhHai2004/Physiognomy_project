# Eyelid Classifier Module

This module provides eyelid classification functionality for the feng_shui project using a trained EfficientNet-based deep learning model.

## Overview

The eyelid classifier can distinguish between:
- **Single-lid eyes** (Mắt một mí)
- **Double-lid eyes** (Mắt hai mí)

## Module Structure

```
eyelid_classifier/
├── configs/
│   ├── __init__.py
│   └── config.py          # Configuration classes
├── src/
│   ├── __init__.py
│   ├── model.py           # EfficientNet-based model architecture
│   ├── data_preprocessing.py  # Data loading and preprocessing
│   └── utils.py           # Utility functions
├── checkpoints/           # Trained model checkpoints
├── __init__.py
├── inference.py           # Main inference interface
├── requirements.txt       # Python dependencies
├── test_integration.py    # Integration tests
└── README.md             # This file
```

## Quick Start

### Basic Usage

```python
from models.eyesshape import predict_eyesshape

# Predict eyelid type for an image
result = predict_eyesshape("path/to/image.jpg")
print(result)  # Output: "Hình dáng mắt: Mắt hai mí (Độ tin cậy: 95.23%)"
```

### Advanced Usage

```python
from models.eyelid_classifier.inference import EyelidInference

# Initialize inference
inference = EyelidInference()

# Get detailed prediction
result = inference.predict("path/to/image.jpg")
print(f"Prediction: {result['prediction']}")
print(f"Confidence: {result['confidence']:.2%}")
print(f"Probabilities: {result['probabilities']}")
```

## Model Architecture

- **Backbone**: EfficientNet-B0 (pre-trained on ImageNet)
- **Input Size**: 224x224 pixels
- **Classes**: 2 (single-lid, double-lid)
- **Architecture**: Transfer learning with custom classifier head
- **Features**: 
  - Batch normalization and dropout for regularization
  - Data augmentation during training
  - Class weighting for imbalanced datasets

## Training Details

The model was trained on a custom dataset with the following configuration:
- **Optimizer**: AdamW with learning rate 1e-3
- **Scheduler**: CosineAnnealingLR
- **Loss Function**: CrossEntropyLoss with class weights
- **Metrics**: Accuracy, F1-Score, Precision, Recall
- **Validation**: Best model achieved ~94% accuracy

## Dependencies

Core dependencies (see `requirements.txt`):
- PyTorch >= 1.9.0
- PyTorch Lightning >= 1.5.0
- Albumentations >= 1.1.0
- OpenCV >= 4.5.0
- Pillow >= 8.0.0

## Testing

Run the integration test to verify everything is working:

```bash
cd models/eyelid_classifier
python test_integration.py
```

## Integration with feng_shui

The module is integrated into the main feng_shui application through the `models/eyesshape.py` interface:

1. The `predict_eyesshape()` function automatically uses the trained model
2. Returns Vietnamese text suitable for the feng_shui application
3. Includes confidence scores for reliability assessment
4. Graceful fallback if the model is not available

## Model Checkpoints

Trained model checkpoints should be placed in the `checkpoints/` directory. The system will automatically load the best available checkpoint based on validation accuracy.

Common checkpoint naming convention:
- `eyelid-classifier-epoch=XX-val_acc=X.XXX.ckpt`

## Error Handling

The module includes comprehensive error handling:
- Graceful degradation if model is not available
- Fallback responses for prediction errors
- Detailed logging for debugging

## Performance

- **Inference Time**: ~50-100ms per image (GPU)
- **Memory Usage**: ~500MB (model loaded)
- **Accuracy**: ~94% on validation set
- **Supported Formats**: JPG, PNG, BMP

## Future Improvements

Potential enhancements:
1. Support for more eyelid shape categories
2. Integration with eye geometry analysis
3. Batch processing optimization
4. Mobile/edge deployment optimization
