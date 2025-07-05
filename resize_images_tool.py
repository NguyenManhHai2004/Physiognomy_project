#!/usr/bin/env python3
"""
Practical example for using the image resize function in your feng shui project.
This script demonstrates how to process images in your actual project folders.
"""

import sys
from pathlib import Path

# Add the utils module to path
utils_path = Path(__file__).parent / "models" / "eyes_service" / "module2_eyelid_classification" / "src"
sys.path.insert(0, str(utils_path))

from utils import resize_images_in_folder, batch_resize_640_to_224, setup_logging

def process_feng_shui_images():
    """Process images in the feng shui project folders."""
    
    # Setup logging
    logger = setup_logging(log_level="INFO")
    
    # Define project paths
    project_root = Path(__file__).parent
    
    # Common folders that might contain images
    image_folders = [
        project_root / "temp",
        project_root / "static",
        # Add more folders as needed
    ]
    
    print("=== Feng Shui Image Processing ===\n")
    
    for folder in image_folders:
        if not folder.exists():
            print(f"Folder not found: {folder}")
            continue
            
        print(f"Processing folder: {folder}")
        
        # First, do a dry run to see what would be processed
        stats = resize_images_in_folder(
            folder_path=folder,
            target_size=(224, 224),
            source_size=(640, 640),
            dry_run=True
        )
        
        print(f"  Found {stats['total_images']} total images")
        print(f"  Found {stats['matching_size']} images with 640x640 resolution")
        
        if stats['matching_size'] > 0:
            print(f"  Images that would be resized:")
            for file_path in stats['processed_files']:
                print(f"    - {Path(file_path).name}")
            
            # Ask for confirmation
            response = input(f"\n  Resize {stats['matching_size']} images? (y/n): ")
            
            if response.lower() in ['y', 'yes']:
                # Create output folder for safety
                output_folder = folder.parent / f"{folder.name}_resized_224x224"
                
                # Process the images
                final_stats = resize_images_in_folder(
                    folder_path=folder,
                    target_size=(224, 224),
                    source_size=(640, 640),
                    output_folder=output_folder,
                    use_reflective_padding=True,
                    quality=95,
                    dry_run=False
                )
                
                print(f"  ✓ Successfully processed: {final_stats['processed_successfully']}")
                print(f"  ✗ Errors: {final_stats['errors']}")
                print(f"  📁 Output saved to: {output_folder}")
                
                if final_stats['errors'] > 0:
                    print(f"  Error details:")
                    for error in final_stats['error_details']:
                        print(f"    - {error}")
            else:
                print("  Skipped by user choice")
        else:
            print("  No 640x640 images found")
        
        print()  # Empty line for separation

def batch_process_specific_folder():
    """Example of processing a specific folder."""
    
    # Example: Process images in the temp folder
    temp_folder = Path(__file__).parent / "temp"
    
    if temp_folder.exists():
        print("=== Batch Processing Example ===\n")
        
        # Use the convenience function
        stats = batch_resize_640_to_224(
            input_folder=temp_folder,
            output_folder=temp_folder.parent / "temp_resized",
            dry_run=True  # Set to False when ready to process
        )
        
        print(f"Batch processing results:")
        print(f"  - Total images: {stats['total_images']}")
        print(f"  - Would resize: {stats['matching_size']} images")
        
        if stats['matching_size'] > 0:
            print("\nTo actually process these images, change dry_run=False")
        else:
            print("\nNo 640x640 images found for processing")
    else:
        print("Temp folder not found for batch processing example")

def custom_processing_example():
    """Example with custom parameters."""
    
    print("\n=== Custom Processing Example ===\n")
    
    # Example with custom parameters
    example_code = """
# Custom processing with different settings
stats = resize_images_in_folder(
    folder_path="path/to/your/images",
    target_size=(224, 224),           # Target size
    source_size=(640, 640),           # Only process these dimensions
    output_folder="path/to/output",   # Save to different folder
    use_reflective_padding=True,      # Better quality
    preserve_aspect_ratio=False,      # Allow stretching for exact size
    quality=95,                       # High JPEG quality
    supported_formats=['.jpg', '.png'], # Only these formats
    dry_run=True                      # Preview mode
)

# Check results
print(f"Would process {stats['matching_size']} images")
"""
    
    print("Example code for custom processing:")
    print(example_code)

if __name__ == "__main__":
    print("Feng Shui Image Resize Tool")
    print("=" * 50)
    
    while True:
        print("\nChoose an option:")
        print("1. Process all project folders")
        print("2. Batch process temp folder")
        print("3. Show custom processing example")
        print("4. Exit")
        
        choice = input("\nEnter your choice (1-4): ")
        
        if choice == "1":
            process_feng_shui_images()
        elif choice == "2":
            batch_process_specific_folder()
        elif choice == "3":
            custom_processing_example()
        elif choice == "4":
            print("Goodbye!")
            break
        else:
            print("Invalid choice. Please try again.")
