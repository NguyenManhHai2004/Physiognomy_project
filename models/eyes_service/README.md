# Eyes Analysis Service

This service integrates two key modules for comprehensive eye analysis in the feng_shui project:

## Modules

1. **Module 1: Eye Geometry Analysis**
   - Eye Direction Classification
   - Eye Shape Classification
   - Eye Spacing Classification

2. **Module 2: Eyelid Classification**
   - Single Eyelid vs. Double Eyelid Classification

## Quick Start

Run the integrated inference on a sample image:

```bash
cd models/eyes_service
python run_inference.py
```

The script will analyze the sample image located at `data/sample/1.jpg` and output a JSON result with the following attributes:

```json
{
    "eye_direction": "forward/upward/downward",
    "eye_shape": "almond/round/narrow",
    "eye_spacing": "wide/normal/close",
    "eyelid_type": "single_lid/double_lid"
}
```

## Integration API

The main API is provided through the `eyesshape.py` module:

```python
from models.eyesshape import predict_eyesshape

# Analyze any image
result = predict_eyesshape("path/to/image.jpg")
print(result)
```

## Model Checkpoints

- Module 1: Uses rule-based analysis with geometric thresholds
- Module 2: Uses a deep learning model for eyelid classification
  - Checkpoint location: `models/eyes_service/module2_eyelid_classification/checkpoints/`

## Installation

Install all required dependencies using the consolidated requirements file:

```bash
pip install -r requirements.txt
```

This single requirements file includes all dependencies for both Module 1 (Eye Geometry) and Module 2 (Eyelid Classification).

## Troubleshooting

If you encounter import errors, ensure the proper paths are set:

```python
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent))  # Add models directory to path
```

For issues with specific modules, check the integration troubleshooting in `run_inference.py`, which includes fallback mechanisms for both direct and integrated approaches.
