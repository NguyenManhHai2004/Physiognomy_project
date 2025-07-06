"""
Training Launcher for Eyelid Classification

This script provides an easy way to start training with different configurations.
"""

import argparse
import os
import sys
from pathlib import Path

def setup_environment():
    """Setup the feng_shui environment and check dependencies."""
    print("🔧 Setting up environment...")
    
    # Check if we're in the correct directory
    current_dir = Path.cwd()
    if not (current_dir / "modal_app.py").exists():
        print("❌ Please run this script from the module2_eyelid_classification directory")
        sys.exit(1)
    
    # Check if Modal is installed
    try:
        import modal
        print("✅ Modal is available")
    except ImportError:
        print("❌ Modal not found. Please install: pip install modal")
        sys.exit(1)
    
    # Check if data directory exists
    data_dir = current_dir / "data"
    if not data_dir.exists():
        print(f"⚠️ Data directory not found: {data_dir}")
        print("Run: python prepare_data.py --create-sample to create sample structure")
        return False
    
    print("✅ Environment setup complete")
    return True

def train_local():
    """Train the model locally (requires local GPU)."""
    print("🏋️ Starting local training...")
    
    cmd = [
        "python", "train.py",
        "--data-dir", "data",
        "--output-dir", "outputs",
        "--max-epochs", "50",  # Reduced for local testing
        "--batch-size", "16"   # Smaller batch size for local GPU
    ]
    
    print(f"Running: {' '.join(cmd)}")
    os.system(" ".join(cmd))

def train_modal(args):
    """Train the model on Modal cloud."""
    print("☁️ Starting Modal cloud training...")
    
    # Prepare Modal command
    modal_cmd = [
        "modal", "run", "modal_app.py", "train",
        "--learning-rate", str(args.learning_rate),
        "--batch-size", str(args.batch_size),
        "--max-epochs", str(args.max_epochs),
        "--backbone", args.backbone,
        "--run-name", args.run_name
    ]
    
    print(f"Running: {' '.join(modal_cmd)}")
    os.system(" ".join(modal_cmd))

def evaluate_model(model_path=None):
    """Evaluate the trained model."""
    print("📊 Starting model evaluation...")
    
    if model_path:
        cmd = [
            "python", "evaluate.py",
            "--model-path", model_path,
            "--data-dir", "data",
            "--output-dir", "evaluation_results"
        ]
    else:
        # Use Modal evaluation
        cmd = ["modal", "run", "modal_app.py", "evaluate"]
    
    print(f"Running: {' '.join(cmd)}")
    os.system(" ".join(cmd))

def test_inference(model_path, image_path):
    """Test inference on a sample image."""
    print("🔍 Testing inference...")
    
    cmd = [
        "python", "inference.py",
        "--model-path", model_path,
        "--image-path", image_path,
        "--output-dir", "inference_test",
        "--save-visualizations"
    ]
    
    print(f"Running: {' '.join(cmd)}")
    os.system(" ".join(cmd))

def main():
    parser = argparse.ArgumentParser(description="Eyelid Classification Training Launcher")
    
    parser.add_argument("command", choices=[
        "setup", "check-data", "train-local", "train-modal", 
        "evaluate", "test-inference", "full-pipeline"
    ])
    
    # Training arguments
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--max-epochs", type=int, default=100)
    parser.add_argument("--backbone", default="efficientnet_b1",
                       choices=["efficientnet_b0", "efficientnet_b1", "efficientnet_b2"])
    parser.add_argument("--run-name", default="eyelid-training")
    
    # Evaluation arguments
    parser.add_argument("--model-path", type=str, 
                       help="Path to model checkpoint")
    parser.add_argument("--image-path", type=str,
                       help="Path to test image for inference")
    
    args = parser.parse_args()
    
    if args.command == "setup":
        print("🚀 Setting up Eyelid Classification Training Environment")
        print("="*60)
        
        if setup_environment():
            print("\n✅ Setup complete! Next steps:")
            print("1. Organize your data: python prepare_data.py --check")
            print("2. Start training: python launch_training.py train-modal")
            print("3. Evaluate model: python launch_training.py evaluate")
        
    elif args.command == "check-data":
        print("📂 Checking data structure...")
        os.system("python prepare_data.py --check")
        
    elif args.command == "train-local":
        if setup_environment():
            train_local()
            
    elif args.command == "train-modal":
        if setup_environment():
            train_modal(args)
            
    elif args.command == "evaluate":
        evaluate_model(args.model_path)
        
    elif args.command == "test-inference":
        if not args.model_path or not args.image_path:
            print("❌ Please provide --model-path and --image-path")
            sys.exit(1)
        test_inference(args.model_path, args.image_path)
        
    elif args.command == "full-pipeline":
        print("🔄 Running full training and evaluation pipeline...")
        
        if setup_environment():
            print("\n1️⃣ Starting Modal training...")
            train_modal(args)
            
            print("\n2️⃣ Starting evaluation...")
            evaluate_model()
            
            print("\n✅ Full pipeline completed!")
            print("Check outputs/ directory for trained models")
            print("Check evaluation_results/ for evaluation metrics")

if __name__ == "__main__":
    main()
