"""
Model Export Script for Eyelid Classification

This script exports the trained model to various formats for deployment,
including ONNX, TorchScript, and optimized checkpoints.
"""

import argparse
import logging
import sys
from pathlib import Path
from typing import Dict, Optional

import torch
import torch.onnx
import onnx
import onnxruntime
import numpy as np

# Add project root to path
sys.path.append(str(Path(__file__).parent))

from models.eyelid_classifier import EyelidClassifier
from configs.config import Config

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class ModelExporter:
    """Export trained models to various formats for deployment."""
    
    def __init__(
        self,
        model_path: str,
        output_dir: str = "exports",
        device: str = "cpu"
    ):
        """
        Initialize the model exporter.
        
        Args:
            model_path: Path to the trained model checkpoint
            output_dir: Directory to save exported models
            device: Device to use for export ('cpu' or 'cuda')
        """
        self.model_path = model_path
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.device = torch.device(device)
        
        # Initialize components
        self.config = Config()
        self.model = None
        self.input_shape = (1, 3, self.config.data.image_size, self.config.data.image_size)
        
        logger.info(f"ModelExporter initialized with device: {self.device}")
        
    def load_model(self):
        """Load the trained model from checkpoint."""
        logger.info(f"Loading model from: {self.model_path}")
        
        self.model = EyelidClassifier.load_from_checkpoint(
            self.model_path,
            model_config=self.config.model,
            training_config=self.config.training,
            map_location=self.device
        )
        self.model.eval()
        self.model.to(self.device)
        
        logger.info("Model loaded successfully")
        
    def export_to_onnx(
        self,
        opset_version: int = 14,
        dynamic_axes: bool = True,
        optimize: bool = True
    ) -> str:
        """
        Export model to ONNX format.
        
        Args:
            opset_version: ONNX opset version
            dynamic_axes: Whether to use dynamic axes for batch size
            optimize: Whether to optimize the ONNX model
            
        Returns:
            Path to the exported ONNX model
        """
        logger.info("Exporting model to ONNX format...")
        
        # Create dummy input
        dummy_input = torch.randn(self.input_shape, device=self.device)
        
        # Define output path
        onnx_path = self.output_dir / "eyelid_classifier.onnx"
        
        # Define dynamic axes if requested
        dynamic_axes_dict = None
        if dynamic_axes:
            dynamic_axes_dict = {
                'input': {0: 'batch_size'},
                'output': {0: 'batch_size'}
            }
        
        # Export to ONNX
        torch.onnx.export(
            self.model,
            dummy_input,
            str(onnx_path),
            export_params=True,
            opset_version=opset_version,
            do_constant_folding=True,
            input_names=['input'],
            output_names=['output'],
            dynamic_axes=dynamic_axes_dict,
            verbose=False
        )
        
        # Optimize ONNX model if requested
        if optimize:
            try:
                import onnxoptimizer
                onnx_model = onnx.load(str(onnx_path))
                optimized_model = onnxoptimizer.optimize(onnx_model)
                onnx.save(optimized_model, str(onnx_path))
                logger.info("ONNX model optimized successfully")
            except ImportError:
                logger.warning("onnxoptimizer not available, skipping optimization")
        
        # Verify the exported model
        self._verify_onnx_model(str(onnx_path))
        
        logger.info(f"ONNX model exported to: {onnx_path}")
        return str(onnx_path)
    
    def _verify_onnx_model(self, onnx_path: str):
        """Verify the exported ONNX model."""
        try:
            # Load and check the ONNX model
            onnx_model = onnx.load(onnx_path)
            onnx.checker.check_model(onnx_model)
            
            # Test with ONNX Runtime
            ort_session = onnxruntime.InferenceSession(onnx_path)
            
            # Create test input
            test_input = np.random.randn(*self.input_shape).astype(np.float32)
            
            # Run inference
            ort_inputs = {ort_session.get_inputs()[0].name: test_input}
            ort_outputs = ort_session.run(None, ort_inputs)
            
            # Compare with PyTorch output
            with torch.no_grad():
                torch_input = torch.from_numpy(test_input).to(self.device)
                torch_output = self.model(torch_input).cpu().numpy()
                onnx_output = ort_outputs[0]
                
                # Check if outputs are close
                if np.allclose(torch_output, onnx_output, atol=1e-5):
                    logger.info("ONNX model verification successful")
                else:
                    logger.warning("ONNX model outputs differ from PyTorch model")
                    
        except Exception as e:
            logger.error(f"ONNX model verification failed: {e}")
    
    def export_to_torchscript(self, method: str = "trace") -> str:
        """
        Export model to TorchScript format.
        
        Args:
            method: Export method ('trace' or 'script')
            
        Returns:
            Path to the exported TorchScript model
        """
        logger.info(f"Exporting model to TorchScript using {method} method...")
        
        # Define output path
        script_path = self.output_dir / f"eyelid_classifier_{method}.pt"
        
        if method == "trace":
            # Create dummy input for tracing
            dummy_input = torch.randn(self.input_shape, device=self.device)
            
            # Trace the model
            traced_model = torch.jit.trace(self.model, dummy_input)
            
            # Save traced model
            traced_model.save(str(script_path))
            
        elif method == "script":
            # Script the model
            scripted_model = torch.jit.script(self.model)
            
            # Save scripted model
            scripted_model.save(str(script_path))
            
        else:
            raise ValueError(f"Unsupported method: {method}")
        
        # Verify the exported model
        self._verify_torchscript_model(str(script_path))
        
        logger.info(f"TorchScript model exported to: {script_path}")
        return str(script_path)
    
    def _verify_torchscript_model(self, script_path: str):
        """Verify the exported TorchScript model."""
        try:
            # Load the TorchScript model
            loaded_model = torch.jit.load(script_path, map_location=self.device)
            loaded_model.eval()
            
            # Create test input
            test_input = torch.randn(self.input_shape, device=self.device)
            
            # Compare outputs
            with torch.no_grad():
                original_output = self.model(test_input)
                script_output = loaded_model(test_input)
                
                if torch.allclose(original_output, script_output, atol=1e-5):
                    logger.info("TorchScript model verification successful")
                else:
                    logger.warning("TorchScript model outputs differ from original model")
                    
        except Exception as e:
            logger.error(f"TorchScript model verification failed: {e}")
    
    def export_optimized_checkpoint(self) -> str:
        """
        Export an optimized checkpoint for production deployment.
        
        Returns:
            Path to the optimized checkpoint
        """
        logger.info("Creating optimized checkpoint for deployment...")
        
        # Create optimized state dict (remove unnecessary keys)
        state_dict = self.model.state_dict()
        optimized_state_dict = {k: v for k, v in state_dict.items() 
                              if not k.startswith('loss_fn') and not k.startswith('metrics')}
        
        # Create deployment package
        deployment_package = {
            'state_dict': optimized_state_dict,
            'model_config': self.config.model.__dict__,
            'input_shape': self.input_shape,
            'class_names': ["single-lid", "double-lid"],
            'pytorch_version': torch.__version__,
            'model_architecture': 'EyelidClassifier',
            'export_timestamp': torch.tensor(0)  # Placeholder for timestamp
        }
        
        # Define output path
        checkpoint_path = self.output_dir / "eyelid_classifier_optimized.ckpt"
        
        # Save optimized checkpoint
        torch.save(deployment_package, str(checkpoint_path))
        
        logger.info(f"Optimized checkpoint exported to: {checkpoint_path}")
        return str(checkpoint_path)
    
    def create_model_card(self) -> str:
        """
        Create a model card with metadata and usage information.
        
        Returns:
            Path to the model card file
        """
        logger.info("Creating model card...")
        
        model_card_content = f"""# Eyelid Classification Model

## Model Description
- **Architecture**: EfficientNet-B1 based binary classifier
- **Task**: Eyelid type classification (single-lid vs double-lid)
- **Input**: 224x224 RGB eye crop images
- **Output**: Binary classification (0: single-lid, 1: double-lid)

## Model Details
- **Backbone**: {self.config.model.backbone}
- **Pretrained**: {self.config.model.pretrained}
- **Dropout Rate**: {self.config.model.dropout_rate}
- **Input Shape**: {self.input_shape}

## Usage

### PyTorch
```python
import torch
from models.eyelid_classifier import EyelidClassifier

# Load model
model = EyelidClassifier.load_from_checkpoint('eyelid_classifier_optimized.ckpt')
model.eval()

# Inference
with torch.no_grad():
    output = model(input_tensor)
    probability = torch.sigmoid(output)
    prediction = (probability > 0.5).int()
```

### ONNX Runtime
```python
import onnxruntime
import numpy as np

# Load ONNX model
session = onnxruntime.InferenceSession('eyelid_classifier.onnx')

# Inference
input_name = session.get_inputs()[0].name
output = session.run(None, {{input_name: input_array}})
```

### TorchScript
```python
import torch

# Load TorchScript model
model = torch.jit.load('eyelid_classifier_trace.pt')

# Inference
with torch.no_grad():
    output = model(input_tensor)
```

## Preprocessing
- Resize to 224x224 pixels
- Normalize with ImageNet statistics:
  - Mean: [0.485, 0.456, 0.406]
  - Std: [0.229, 0.224, 0.225]

## Performance
- **Input Size**: 224x224x3
- **Parameters**: ~7M (trainable)
- **Inference Speed**: <50ms on GPU
- **Memory Usage**: <2GB GPU memory

## Export Information
- **PyTorch Version**: {torch.__version__}
- **Export Date**: Generated automatically
- **ONNX Opset**: 14
- **Dynamic Batching**: Supported

## License
Internal use only
"""
        
        # Save model card
        card_path = self.output_dir / "MODEL_CARD.md"
        with open(card_path, "w") as f:
            f.write(model_card_content)
        
        logger.info(f"Model card created at: {card_path}")
        return str(card_path)
    
    def run_full_export(
        self,
        export_onnx: bool = True,
        export_torchscript: bool = True,
        export_optimized: bool = True,
        create_card: bool = True
    ) -> Dict[str, str]:
        """
        Run complete export pipeline.
        
        Args:
            export_onnx: Whether to export to ONNX
            export_torchscript: Whether to export to TorchScript
            export_optimized: Whether to create optimized checkpoint
            create_card: Whether to create model card
            
        Returns:
            Dictionary of exported file paths
        """
        logger.info("Starting full model export pipeline...")
        
        # Load model
        self.load_model()
        
        exported_files = {}
        
        # Export to ONNX
        if export_onnx:
            try:
                onnx_path = self.export_to_onnx()
                exported_files['onnx'] = onnx_path
            except Exception as e:
                logger.error(f"ONNX export failed: {e}")
        
        # Export to TorchScript (both trace and script)
        if export_torchscript:
            try:
                trace_path = self.export_to_torchscript(method="trace")
                exported_files['torchscript_trace'] = trace_path
                
                script_path = self.export_to_torchscript(method="script")
                exported_files['torchscript_script'] = script_path
            except Exception as e:
                logger.error(f"TorchScript export failed: {e}")
        
        # Export optimized checkpoint
        if export_optimized:
            try:
                checkpoint_path = self.export_optimized_checkpoint()
                exported_files['optimized_checkpoint'] = checkpoint_path
            except Exception as e:
                logger.error(f"Optimized checkpoint export failed: {e}")
        
        # Create model card
        if create_card:
            try:
                card_path = self.create_model_card()
                exported_files['model_card'] = card_path
            except Exception as e:
                logger.error(f"Model card creation failed: {e}")
        
        logger.info("Model export pipeline completed!")
        logger.info(f"Exported files: {list(exported_files.keys())}")
        
        return exported_files


def main():
    """Main export function with CLI arguments."""
    parser = argparse.ArgumentParser(description="Export Eyelid Classification Model")
    
    parser.add_argument("--model-path", type=str, required=True,
                       help="Path to the trained model checkpoint")
    parser.add_argument("--output-dir", type=str, default="exports",
                       help="Directory to save exported models")
    parser.add_argument("--device", type=str, default="cpu",
                       choices=["cpu", "cuda"],
                       help="Device to use for export")
    parser.add_argument("--no-onnx", action="store_true",
                       help="Skip ONNX export")
    parser.add_argument("--no-torchscript", action="store_true",
                       help="Skip TorchScript export")
    parser.add_argument("--no-optimized", action="store_true",
                       help="Skip optimized checkpoint export")
    parser.add_argument("--no-model-card", action="store_true",
                       help="Skip model card creation")
    
    args = parser.parse_args()
    
    # Run export
    try:
        exporter = ModelExporter(
            model_path=args.model_path,
            output_dir=args.output_dir,
            device=args.device
        )
        
        exported_files = exporter.run_full_export(
            export_onnx=not args.no_onnx,
            export_torchscript=not args.no_torchscript,
            export_optimized=not args.no_optimized,
            create_card=not args.no_model_card
        )
        
        print("\n" + "="*60)
        print("MODEL EXPORT COMPLETED")
        print("="*60)
        print(f"Output directory: {args.output_dir}")
        print("\nExported files:")
        for export_type, file_path in exported_files.items():
            print(f"  {export_type}: {file_path}")
        print("="*60)
        
    except Exception as e:
        logger.error(f"Export failed: {e}")
        raise


if __name__ == "__main__":
    main()
