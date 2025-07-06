"""
Modal App for Eyelid Classification Training and Inference

This script sets up a Modal cloud environment for training and inference
of the eyelid classification model using A100 GPUs.
"""

import modal
import os
from pathlib import Path

# Create Modal app
app = modal.App("eyelid-classifier")

# Create a Modal volume for storing data and models
volume = modal.Volume.from_name("eyelid-data", create_if_missing=True)

# Define the GPU image with all required dependencies
image = (
    modal.Image.debian_slim(python_version="3.10")
    .pip_install([
        "torch>=2.0.0",
        "torchvision>=0.15.0",
        "pytorch-lightning>=2.0.0",
        "timm>=0.9.0",
        "albumentations>=1.3.0",
        "wandb>=0.15.0",
        "opencv-python>=4.8.0",
        "mediapipe>=0.10.0",
        "scikit-learn>=1.3.0",
        "pandas>=2.0.0",
        "numpy>=1.24.0",
        "Pillow>=10.0.0",
        "matplotlib>=3.7.0",
        "seaborn>=0.12.0",
        "torchmetrics>=1.0.0",
        "grad-cam>=1.4.0",
        "onnx>=1.14.0",
        "onnxruntime>=1.15.0",
        "pydantic>=2.0.0",
    ])
    .apt_install(["libgl1-mesa-glx", "libglib2.0-0", "libsm6", "libxext6", "libxrender-dev", "libgomp1"])
    .add_local_dir(".", remote_path="/workspace")
)

@app.function(
    image=image,
    gpu="A100-40GB",
    volumes={"/data": volume},
    timeout=7200,  # 2 hours
    # WandB secret is optional - training will work without it
)
def train_model(
    learning_rate: float = 1e-3,
    batch_size: int = 32,
    max_epochs: int = 100,
    backbone: str = "efficientnet_b1",
    use_class_weights: bool = True,
    wandb_project: str = "eyelid-classification",
    run_name: str = "modal-training"
):
    """
    Train the eyelid classification model on Modal's A100 GPU.
    
    Args:
        learning_rate: Learning rate for training
        batch_size: Batch size for training
        max_epochs: Maximum number of epochs
        backbone: Model backbone (efficientnet_b0, efficientnet_b1, efficientnet_b2)
        use_class_weights: Whether to use class weights for imbalanced data
        wandb_project: Weights & Biases project name
        run_name: Run name for logging
    
    Returns:
        dict: Training results and model path
    """
    import sys
    import os
    
    # Set working directory and Python path
    os.chdir("/workspace")
    sys.path.insert(0, "/workspace")
    
    import torch
    import pytorch_lightning as pl
    from pytorch_lightning.callbacks import ModelCheckpoint, EarlyStopping, LearningRateMonitor
    from pytorch_lightning.loggers import WandbLogger
    import wandb
    
    # Import our modules
    from models.eyelid_classifier import EyelidClassifier
    from data.datamodule import EyeDataModule
    from configs.config import Config, ModelConfig, TrainingConfig, DataConfig
    
    # Set up configuration
    config = Config()
    config.training.learning_rate = learning_rate
    config.data.batch_size = batch_size
    config.training.max_epochs = max_epochs
    config.model.backbone = backbone
    config.training.wandb_project = wandb_project
    
    # Initialize WandB (optional)
    wandb_logger = None
    try:
        if "WANDB_API_KEY" in os.environ and len(os.environ["WANDB_API_KEY"]) == 40:
            wandb.login(key=os.environ["WANDB_API_KEY"])
            wandb_logger = WandbLogger(
                project=wandb_project,
                name=run_name,
                log_model=True
            )
            print("WandB logging enabled")
        else:
            print("WandB API key not found or invalid, proceeding without WandB logging")
    except Exception as e:
        print(f"WandB initialization failed: {e}, proceeding without WandB logging")
    
    # Setup data module
    data_module = EyeDataModule(
        data_dir="/workspace/data",
        config=config.data,
        augmentation_config=config.augmentation
    )
    data_module.setup()
    
    # Calculate class weights if requested
    class_weights = None
    if use_class_weights:
        class_weights = data_module.get_class_weights()
        print(f"Using class weights: {class_weights}")
    
    # Initialize model
    model = EyelidClassifier(
        model_config=config.model,
        training_config=config.training,
        class_weights=class_weights
    )
    
    # Callbacks
    checkpoint_callback = ModelCheckpoint(
        dirpath="/data/checkpoints",
        filename="eyelid_classifier_best",
        monitor="val_f1",
        mode="max",
        save_top_k=1,
        save_last=True
    )
    
    early_stopping = EarlyStopping(
        monitor="val_f1",
        mode="max",
        patience=config.training.early_stopping_patience,
        verbose=True
    )
    
    lr_monitor = LearningRateMonitor(logging_interval="epoch")
    
    # Trainer
    trainer = pl.Trainer(
        max_epochs=config.training.max_epochs,
        accelerator="gpu",
        devices=1,
        precision="16-mixed" if config.training.mixed_precision else "32-true",
        callbacks=[checkpoint_callback, early_stopping, lr_monitor],
        logger=wandb_logger,
        log_every_n_steps=10,
        val_check_interval=1.0,
        gradient_clip_val=config.training.gradient_clip_val,
        enable_model_summary=True
    )
    
    # Train the model
    print("Starting training...")
    trainer.fit(model, data_module)
    
    # Test the model
    print("Testing best model...")
    best_model_path = checkpoint_callback.best_model_path
    trainer.test(model, data_module, ckpt_path=best_model_path)
    
    # Sync volume to ensure model is saved
    volume.commit()
    
    return {
        "best_model_path": best_model_path,
        "best_score": checkpoint_callback.best_model_score.item(),
        "training_completed": True
    }


@app.function(
    image=image,
    gpu="T4",
    volumes={"/data": volume},
    timeout=300  # 5 minutes
)
def evaluate_model(model_path: str = "/data/checkpoints/eyelid_classifier_best.ckpt"):
    """
    Evaluate the trained model on test data.
    
    Args:
        model_path: Path to the trained model checkpoint
        
    Returns:
        dict: Evaluation metrics and results
    """
    import sys
    sys.path.append("/workspace")
    
    import torch
    import numpy as np
    from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
    from models.eyelid_classifier import EyelidClassifier
    from data.datamodule import EyeDataModule
    from configs.config import Config
    import json
    
    # Setup configuration
    config = Config()
    
    # Setup data module
    data_module = EyeDataModule(
        data_dir="/workspace/data",
        config=config.data,
        augmentation_config=config.augmentation
    )
    data_module.setup()
    
    # Load model
    model = EyelidClassifier.load_from_checkpoint(
        model_path,
        model_config=config.model,
        training_config=config.training
    )
    model.eval()
    
    # Get test predictions
    predictions = []
    true_labels = []
    probabilities = []
    
    test_loader = data_module.test_dataloader()
    
    with torch.no_grad():
        for batch in test_loader:
            images, labels = batch
            if torch.cuda.is_available():
                images = images.cuda()
                model = model.cuda()
            
            logits = model(images)
            probs = torch.sigmoid(logits)
            preds = (probs > 0.5).int()
            
            predictions.extend(preds.cpu().numpy())
            true_labels.extend(labels.numpy())
            probabilities.extend(probs.cpu().numpy())
    
    # Calculate metrics
    predictions = np.array(predictions)
    true_labels = np.array(true_labels)
    probabilities = np.array(probabilities)
    
    # Classification report
    class_report = classification_report(
        true_labels, predictions,
        target_names=["single", "double"],
        output_dict=True
    )
    
    # Confusion matrix
    conf_matrix = confusion_matrix(true_labels, predictions)
    
    # AUC score
    auc_score = roc_auc_score(true_labels, probabilities)
    
    results = {
        "classification_report": class_report,
        "confusion_matrix": conf_matrix.tolist(),
        "auc_score": float(auc_score),
        "accuracy": float(class_report["accuracy"]),
        "macro_f1": float(class_report["macro avg"]["f1-score"]),
        "test_samples": len(true_labels)
    }
    
    # Save results
    with open("/data/evaluation_results.json", "w") as f:
        json.dump(results, f, indent=2)
    
    volume.commit()
    
    print("\n=== Evaluation Results ===")
    print(f"Accuracy: {results['accuracy']:.4f}")
    print(f"Macro F1-Score: {results['macro_f1']:.4f}")
    print(f"AUC Score: {results['auc_score']:.4f}")
    print(f"Test Samples: {results['test_samples']}")
    
    return results


@app.function(
    image=image,
    gpu="T4",
    volumes={"/data": volume},
    timeout=60  # 1 minute
)
def predict_from_face(face_image_bytes: bytes, confidence_threshold: float = 0.5):
    """
    Predict eyelid type from a full face image.
    
    Args:
        face_image_bytes: Face image as bytes
        confidence_threshold: Confidence threshold for predictions
        
    Returns:
        dict: Prediction results for both eyes
    """
    import sys
    sys.path.append("/workspace")
    
    import torch
    import cv2
    import numpy as np
    from PIL import Image
    import io
    import base64
    
    from models.eyelid_classifier import EyelidClassifier
    from utils.eye_cropper import EyeCropper
    from configs.config import Config
    
    # Setup configuration
    config = Config()
    
    # Load model
    model_path = "/data/checkpoints/eyelid_classifier_best.ckpt"
    model = EyelidClassifier.load_from_checkpoint(
        model_path,
        model_config=config.model,
        training_config=config.training
    )
    model.eval()
    if torch.cuda.is_available():
        model = model.cuda()
    
    # Convert bytes to image
    face_image = Image.open(io.BytesIO(face_image_bytes))
    face_array = np.array(face_image)
    
    # Extract eye crops
    eye_cropper = EyeCropper()
    eye_crops = eye_cropper.extract_eyes(face_array)
    
    if eye_crops is None:
        return {
            "error": "No eyes detected in the image",
            "left_eye": None,
            "right_eye": None
        }
    
    results = {}
    
    # Process each eye
    for eye_side, eye_data in eye_crops.items():
        if eye_data is None:
            results[eye_side] = {
                "prediction": "unknown",
                "confidence": 0.0,
                "error": "Eye not detected"
            }
            continue
        
        eye_image = eye_data["image"]
        bbox = eye_data["bbox"]
        
        # Preprocess eye image
        eye_tensor = eye_cropper.preprocess_eye(eye_image)
        if torch.cuda.is_available():
            eye_tensor = eye_tensor.cuda()
        
        # Make prediction
        with torch.no_grad():
            logits = model(eye_tensor.unsqueeze(0))
            probability = torch.sigmoid(logits).item()
            prediction = "double" if probability > confidence_threshold else "single"
            confidence = max(probability, 1 - probability)
        
        # Convert eye image to base64 for return
        eye_pil = Image.fromarray(eye_image)
        eye_buffer = io.BytesIO()
        eye_pil.save(eye_buffer, format="JPEG")
        eye_base64 = base64.b64encode(eye_buffer.getvalue()).decode()
        
        results[eye_side] = {
            "prediction": prediction,
            "confidence": float(confidence),
            "probability_double_lid": float(probability),
            "bbox": bbox,
            "eye_image_base64": eye_base64
        }
    
    return results


@app.function(
    image=image,
    gpu="T4",
    volumes={"/data": volume},
    timeout=60  # 1 minute
)
def test_inference_with_sample():
    """
    Test inference function with a sample image from the data directory.
    
    Returns:
        dict: Test results
    """
    import sys
    sys.path.append("/workspace")
    
    import torch
    import cv2
    import numpy as np
    from PIL import Image
    import os
    import glob
    
    from models.eyelid_classifier import EyelidClassifier
    from utils.eye_cropper import EyeCropper
    from configs.config import Config
    
    # Setup configuration
    config = Config()
    
    # Load model
    model_path = "/data/checkpoints/eyelid_classifier_best.ckpt"
    if not os.path.exists(model_path):
        return {
            "error": "Model checkpoint not found",
            "model_path": model_path
        }
    
    model = EyelidClassifier.load_from_checkpoint(
        model_path,
        model_config=config.model,
        training_config=config.training
    )
    model.eval()
    if torch.cuda.is_available():
        model = model.cuda()
    
    # Find a test image from the data directory
    test_dirs = [
        "/workspace/data/processed/test/single",
        "/workspace/data/processed/test/double",
        "/workspace/data/raw/single_eyelids",
        "/workspace/data/raw/double_eyelids"
    ]
    
    test_image_path = None
    for test_dir in test_dirs:
        if os.path.exists(test_dir):
            image_files = glob.glob(os.path.join(test_dir, "*.jpg")) + \
                         glob.glob(os.path.join(test_dir, "*.jpeg")) + \
                         glob.glob(os.path.join(test_dir, "*.png"))
            if image_files:
                test_image_path = image_files[0]
                break
    
    if test_image_path is None:
        return {
            "error": "No test images found in data directories",
            "searched_dirs": test_dirs
        }
    
    # Load and process the test image
    try:
        face_image = Image.open(test_image_path)
        face_array = np.array(face_image)
        
        # Extract eye crops
        eye_cropper = EyeCropper()
        eye_crops = eye_cropper.extract_eyes(face_array)
        
        if eye_crops is None:
            return {
                "error": "No eyes detected in test image",
                "test_image_path": test_image_path
            }
        
        results = {"test_image_path": test_image_path}
        
        # Process each eye
        for eye_side, eye_data in eye_crops.items():
            if eye_data is None:
                results[eye_side] = {
                    "prediction": "unknown",
                    "confidence": 0.0,
                    "error": "Eye not detected"
                }
                continue
            
            eye_image = eye_data["image"]
            bbox = eye_data["bbox"]
            
            # Preprocess eye image
            eye_tensor = eye_cropper.preprocess_eye(eye_image)
            if torch.cuda.is_available():
                eye_tensor = eye_tensor.cuda()
            
            # Make prediction
            with torch.no_grad():
                logits = model(eye_tensor.unsqueeze(0))
                probability = torch.sigmoid(logits).item()
                prediction = "double" if probability > 0.5 else "single"
                confidence = max(probability, 1 - probability)
            
            results[eye_side] = {
                "prediction": prediction,
                "confidence": float(confidence),
                "probability_double_lid": float(probability),
                "bbox": bbox
            }
        
        return results
        
    except Exception as e:
        return {
            "error": f"Error processing test image: {str(e)}",
            "test_image_path": test_image_path
        }


# CLI functions for local execution
@app.local_entrypoint()
def main():
    """Local entrypoint for testing Modal functions"""
    import argparse
    
    parser = argparse.ArgumentParser(description="Eyelid Classification Modal App")
    parser.add_argument("command", choices=["train", "evaluate", "test-inference", "predict", "upload-data"])
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--max-epochs", type=int, default=100)
    parser.add_argument("--backbone", default="efficientnet_b1")
    parser.add_argument("--run-name", default="modal-training")
    parser.add_argument("--image-path", type=str, help="Path to image for prediction")
    parser.add_argument("--confidence", type=float, default=0.5, help="Confidence threshold")
    
    args = parser.parse_args()
    
    if args.command == "train":
        print("Starting training on Modal...")
        result = train_model.remote(
            learning_rate=args.learning_rate,
            batch_size=args.batch_size,
            max_epochs=args.max_epochs,
            backbone=args.backbone,
            run_name=args.run_name
        )
        print(f"Training completed: {result}")
        
    elif args.command == "evaluate":
        print("Starting evaluation on Modal...")
        result = evaluate_model.remote()
        print(f"Evaluation completed: {result}")
        
    elif args.command == "test-inference":
        print("Testing inference with sample data...")
        result = test_inference_with_sample.remote()
        print(f"Test results: {result}")
        
    elif args.command == "predict":
        if not args.image_path:
            print("❌ --image-path is required for prediction")
            return
            
        from pathlib import Path
        img_path = Path(args.image_path)
        if not img_path.exists():
            print(f"❌ Image not found: {args.image_path}")
            return
            
        print(f"Predicting eyelid type for: {args.image_path}")
        
        # Read image
        with open(img_path, "rb") as f:
            image_bytes = f.read()
        
        result = predict_from_face.remote(
            face_image_bytes=image_bytes,
            confidence_threshold=args.confidence
        )
        
        print("📊 Prediction Results:")
        if "error" in result:
            print(f"   ❌ Error: {result['error']}")
        else:
            for eye_side in ["left_eye", "right_eye"]:
                if eye_side in result:
                    eye_result = result[eye_side]
                    if eye_result is None:
                        print(f"   👁️  {eye_side.replace('_', ' ').title()}: Not detected")
                    elif "error" in eye_result:
                        print(f"   👁️  {eye_side.replace('_', ' ').title()}: {eye_result['error']}")
                    else:
                        prediction = eye_result.get("prediction", "unknown")
                        confidence = eye_result.get("confidence", 0.0)
                        prob_double = eye_result.get("probability_double_lid", 0.0)
                        
                        emoji = "👁️‍🗨️" if prediction == "double" else "👁️"
                        print(f"   {emoji} {eye_side.replace('_', ' ').title()}: {prediction.upper()}")
                        print(f"      Confidence: {confidence:.3f}")
                        print(f"      P(Double): {prob_double:.3f}")
        
    elif args.command == "upload-data":
        print("Uploading data to Modal volume...")
        # This would upload local data to the Modal volume
        pass


if __name__ == "__main__":
    main()
