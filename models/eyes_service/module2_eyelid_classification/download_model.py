"""
Download the best model checkpoint from Modal volume to local storage
"""

import modal
import os
from pathlib import Path

app = modal.App("download-model")

# Use the same volume
volume = modal.Volume.from_name("eyelid-data", create_if_missing=True)

# Simple image for downloading
image = modal.Image.debian_slim(python_version="3.10")

@app.function(
    image=image,
    volumes={"/data": volume},
    timeout=300  # 5 minutes
)
def download_checkpoint():
    """
    Download the best model checkpoint from Modal volume.
    
    Returns:
        bytes: Model checkpoint file content
    """
    import os
    
    model_path = "/data/checkpoints/eyelid_classifier_best.ckpt"
    
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model checkpoint not found at: {model_path}")
    
    print(f"📦 Reading model checkpoint from: {model_path}")
    print(f"📏 File size: {os.path.getsize(model_path) / (1024*1024):.1f} MB")
    
    with open(model_path, "rb") as f:
        model_data = f.read()
    
    print("✅ Model checkpoint read successfully")
    return model_data

@app.local_entrypoint()
def main():
    """Download the model checkpoint locally"""
    print("🚀 Downloading best model checkpoint from Modal...")
    
    # Create local directory for models
    local_model_dir = Path("./saved_models")
    local_model_dir.mkdir(exist_ok=True)
    
    # Download model data
    model_data = download_checkpoint.remote()
    
    # Save to local file
    local_model_path = local_model_dir / "eyelid_classifier_best.ckpt"
    
    print(f"💾 Saving model to: {local_model_path}")
    with open(local_model_path, "wb") as f:
        f.write(model_data)
    
    print(f"✅ Model downloaded successfully!")
    print(f"📂 Local path: {local_model_path.absolute()}")
    print(f"📏 File size: {len(model_data) / (1024*1024):.1f} MB")

if __name__ == "__main__":
    main()
