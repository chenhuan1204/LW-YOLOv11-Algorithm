import sys
import os
from ultralytics import YOLO

# Add the directory containing custom modules to the Python path
# This is crucial for Ultralytics to find WCLFF and DFW
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

# Import the custom modules (even though they are not directly used here, 
# this ensures they are registered in the Python environment)
try:
    from lw_modules import WCLFF, DFW
    print("Custom modules WCLFF and DFW imported successfully.")
except ImportError as e:
    print(f"Error importing custom modules: {e}")
    print("Please ensure lw_modules.py is in the correct path.")
    sys.exit(1)

# --- Configuration ---
# The YAML file for the model architecture (with WCLFF and DFW)
MODEL_CONFIG = 'cfg/models/lw_yolov11_n.yaml'
# The YAML file for the dataset (using COCO128 as a placeholder)
DATA_CONFIG = 'coco128.yaml'
# Training parameters
EPOCHS = 3
IMG_SIZE = 640
PROJECT_NAME = 'LW_YOLOv11_Project'
RUN_NAME = 'LW_YOLOv11_Nano_Test'

def main():
    """
    Initializes and trains the LW-YOLOv11 model.
    """
    print(f"Starting training for {RUN_NAME}...")
    
    # 1. Initialize the YOLO model with the custom configuration
    try:
        # The YOLO class will parse the YAML and look for the custom modules
        # in the imported namespace.
        model = YOLO(MODEL_CONFIG)
    except Exception as e:
        print(f"Error initializing model from config {MODEL_CONFIG}: {e}")
        print("This often means the custom module names (WCLFF, DFW) in the YAML")
        print("are not correctly registered or imported by Ultralytics.")
        sys.exit(1)

    # 2. Train the model
    # Note: The COCO128 dataset will be automatically downloaded by Ultralytics
    # if it is not found in the specified path.
    try:
        results = model.train(
            data=DATA_CONFIG,
            epochs=EPOCHS,
            imgsz=IMG_SIZE,
            project=PROJECT_NAME,
            name=RUN_NAME,
            # Set a small batch size for the sandbox environment
            batch=4 
        )
        print("\nTraining completed successfully.")
        print(f"Results saved to: {model.trainer.save_dir}")
        
        # 3. Print a summary of the model structure (optional but helpful)
        print("\nModel Structure Summary:")
        print(model.model)
        
    except Exception as e:
        print(f"\nAn error occurred during training: {e}")
        print("Possible causes: missing dataset, incorrect YAML structure, or environment issues.")
        sys.exit(1)

if __name__ == '__main__':
    # Change directory to the project root for relative pathing
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    main()
