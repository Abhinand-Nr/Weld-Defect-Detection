import os
from ultralytics import YOLO

def train_model(data_yaml, model_name="yolov8n.pt", epochs=50, batch_size=16, img_size=640, device=0):
    """
    Trains a YOLOv8 object detection model on the weld defect dataset.
    
    Inputs:
        data_yaml (str): Path to data.yaml dataset config.
        model_name (str): Pre-trained model weights (yolov8n.pt, yolov8s.pt, etc.).
        epochs (int): Number of training epochs.
        batch_size (int): Batch size for training (adjust based on VRAM).
        img_size (int): Input image resolution.
        device (int or str): Device to train on (e.g. 0 for CUDA GPU, or 'cpu').
        
    Outputs:
        Saves training outputs to 'runs/detect/train/'.
    """
    print("=" * 60)
    print("STARTING YOLOv8 WELD DEFECT TRAINING")
    print("=" * 60)
    print(f"Dataset Config:  {data_yaml}")
    print(f"Base Model:      {model_name}")
    print(f"Epochs:          {epochs}")
    print(f"Batch Size:      {batch_size}")
    print(f"Image Size:      {img_size}")
    print(f"Target Device:   {device}")
    print("-" * 60)
    
    # 1. Load the model
    # We load a pre-trained model (recommended for Transfer Learning)
    print(f"Loading pre-trained model '{model_name}'...")
    model = YOLO(model_name)
    
    # 2. Train the model
    # We set key hyperparameter parameters:
    # - val=True: run evaluation on validation set after each epoch
    # - save=True: save model checkpoints and run metrics
    # - project='runs/detect': folder where output run will be saved
    # - name='weld_defect_run': folder name for this training run
    # - cache=False: load images from disk to preserve RAM (or set True for speed)
    # - box, cls, dfl: loss weight multipliers (using YOLOv8 defaults)
    results = model.train(
        data=data_yaml,
        epochs=epochs,
        batch=batch_size,
        imgsz=img_size,
        device=device,
        val=True,
        save=True,
        project="runs/detect",
        name="weld_defect_run",
        exist_ok=True, # overwrite existing run folders with same name instead of creating name2, name3
        seed=42,
        
        # Augmentation settings (tuned for industrial defects):
        hsv_h=0.015,   # image HSV-Hue augmentation (fraction)
        hsv_s=0.7,     # image HSV-Saturation augmentation (fraction)
        hsv_v=0.4,     # image HSV-Value augmentation (fraction)
        degrees=15.0,  # image rotation (+/- deg)
        translate=0.1, # image translation (+/- fraction)
        scale=0.5,     # image scale (+/- gain)
        shear=0.0,     # image shear (+/- deg)
        perspective=0.0, # image perspective (+/- fraction), range 0-0.001
        flipud=0.5,    # image flip up-down (probability)
        fliplr=0.5,    # image flip left-right (probability)
        mosaic=1.0,    # image mosaic (probability) - extremely useful for small defects
        mixup=0.1,     # image mixup (probability)
    )
    
    print("=" * 60)
    print("TRAINING PROCESS COMPLETED")
    print(f"Results saved to: {os.path.abspath('runs/detect/weld_defect_run')}")
    print("=" * 60)
    
    return results

if __name__ == "__main__":
    DATA_YAML = r"c:\Users\abhin\OneDrive\Documents\Summer Internship\weld_defect_detection\data.yaml"
    
    # We will use YOLOv8 Nano (yolov8n.pt), which is lightweight and trains fast,
    # making it perfect for verifying the pipeline and achieving good baseline metrics.
    train_model(
        data_yaml=DATA_YAML,
        model_name="yolov8n.pt",
        epochs=30,          # Set to 30 epochs for a fast baseline run
        batch_size=16,      # Safe batch size for 6GB VRAM
        img_size=640,
        device=0            # Use NVIDIA GPU
    )
