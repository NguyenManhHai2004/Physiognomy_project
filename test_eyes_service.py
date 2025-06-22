"""
Test the integrated eyeshape.py module with sample images
"""

import sys
import os
from pathlib import Path
import json

def test_integrated_eyeshape():
    """Test the complete eyeshape integration with sample images"""
    
    print("Testing Integrated EyeShape Analysis")
    print("=" * 50)
    
    # Add current directory to Python path for imports
    sys.path.insert(0, str(Path(__file__).parent))
    
    # Check sample images
    sample_dir = Path("models/eyes_service/data/sample")
    
    if not sample_dir.exists():
        print(f"Sample directory not found: {sample_dir}")
        return False
    
    sample_images = list(sample_dir.glob("*.jpg")) + list(sample_dir.glob("*.png"))
    
    if not sample_images:
        print(f"No sample images found in {sample_dir}")
        return False
    
    print(f"Found {len(sample_images)} sample image(s):")
    for img in sample_images:
        print(f"{img.name}")
    
    try:
        # Import the integrated eyeshape module
        print(f"\nImporting eyeshape module...")
        from models.eyesshape import predict_eyesshape
        print("Successfully imported predict_eyesshape")
        
        # Test each sample image
        for i, sample_image in enumerate(sample_images, 1):
            print(f"\nTest {i}: Analyzing {sample_image.name}")
            print("-" * 40)
            
            # Convert to relative path for the function
            image_path = str(sample_image)
            
            print(f"Image: {image_path}")
            print(f"Running integrated analysis...")
            
            # Perform the integrated analysis
            result = predict_eyesshape(image_path)
            
            # Display results
            print(f"\nAnalysis Results:")
            print("=" * 30)
            
            print(json.dumps(result, indent=2))
            
            # Analyze each component
            print(f"\nComponent Analysis:")
            components = [
                ("Module 1 - Eye Direction", result.get("eye_direction")),
                ("Module 1 - Eye Shape", result.get("eye_shape")),
                ("Module 1 - Eye Spacing", result.get("eye_spacing")),
                ("Module 2 - Eyelid Type", result.get("eyelid_type"))
            ]
            
            working_count = 0
            for component, value in components:
                if value is not None:
                    print(f"✅ {component}: {value}")
                    working_count += 1
                else:
                    print(f"❌ {component}: Not detected")
            
            # Calculate success rate
            success_rate = (working_count / len(components)) * 100
            print(f"\nSuccess Rate: {working_count}/{len(components)} ({success_rate:.0f}%)")
            
            if working_count == 4:
                print("  PERFECT! All components working!")
            elif working_count >= 3:
                print("✅ EXCELLENT! Most components working!")
            elif working_count >= 2:
                print("GOOD! Multiple components working!")
            else:
                print("NEEDS ATTENTION! Few components working!")
        
        return True
        
    except Exception as e:
        print(f"Error during integration test: {e}")
        import traceback
        traceback.print_exc()
        return False

def test_direct_function_call():
    """Test calling the function directly with relative path"""
    
    print(f"\nDirect Function Call Test")
    print("=" * 40)
    
    try:
        from models.eyesshape import predict_eyesshape
        
        # Use the sample image with relative path as the function expects
        sample_image = "models/eyes_service/data/sample/1.jpg"
        
        if not os.path.exists(sample_image):
            print(f"Sample image not found: {sample_image}")
            return False
        
        print(f"Testing with: {sample_image}")
        print(f"Calling predict_eyesshape()...")
        
        # This is how it would be called in production
        result = predict_eyesshape(sample_image)
        
        print(f"\nFINAL INTEGRATION RESULT:")
        print("=" * 40)
        print(json.dumps(result, indent=2))
        
        # Validate the result structure
        expected_keys = ["eye_direction", "eye_shape", "eye_spacing", "eyelid_type"]
        actual_keys = set(result.keys())
        expected_keys_set = set(expected_keys)
        
        print(f"\n✅ Structure Validation:")
        if actual_keys == expected_keys_set:
            print("✅ Perfect structure - exactly 4 expected attributes")
        else:
            missing = expected_keys_set - actual_keys
            extra = actual_keys - expected_keys_set
            if missing:
                print(f"❌ Missing keys: {missing}")
            if extra:
                print(f"Extra keys: {extra}")
        
        # Count non-null values
        non_null_count = sum(1 for v in result.values() if v is not None)
        print(f"Working predictions: {non_null_count}/4")
        
        if non_null_count == 4:
            print("MISSION ACCOMPLISHED! All modules working perfectly!")
            return True
        else:
            print(f"{4 - non_null_count} module(s) need attention")
            return False
            
    except Exception as e:
        print(f"❌ Error in direct function call: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    print("🚀 INTEGRATED EYESHAPE INFERENCE TEST")
    print("=" * 60)
    
    # Test the integrated system
    integration_success = test_integrated_eyeshape()
    
    if integration_success:
        # Test direct function call
        direct_success = test_direct_function_call()
        
        if direct_success:
            print(f"\n COMPLETE SUCCESS!")
            print("✅ Integration working perfectly!")
            print("✅ All 4 attributes detected!")
            print("✅ Ready for production use!")
        else:
            print(f"\nIntegration working but some modules need attention")
    else:
        print(f"\n❌ Integration test failed")
    
    print("\n" + "=" * 60)
    print("✅ Test completed!")
