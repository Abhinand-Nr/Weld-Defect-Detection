import os
from ultralytics import YOLO

def train_optimized(data_yaml, model_name="yolov8s.pt", epochs=50, batch_size=16, img_size=640, device=0):
    """
    Runs an optimized training session using a larger model capacity (YOLOv8s)
    and more training epochs to achieve higher precision, recall, and mAP.
    """
    print("=" * 60)
    print("STARTING OPTIMIZED YOLOv8 WELD DEFECT TRAINING")
    print("=" * 60)
    print(f"Dataset Config:  {data_yaml}")
    print(f"Model Selection: {model_name}")
    print(f"Epochs:          {epochs}")
    print(f"Batch Size:      {batch_size}")
    print("-" * 60)
    
    # 1. Load the model
    model = YOLO(model_name)
    
    # 2. Optimized Training hyperparameters
    results = model.train(
        data=data_yaml,
        epochs=epochs,
        batch=batch_size,
        imgsz=img_size,
        device=device,
        val=True,
        save=True,
        project="runs/detect",
        name="weld_defect_optimized",
        exist_ok=True,
        seed=42,
        
        # Optimization Tuning:
        optimizer="AdamW",     # Robust optimizer for custom datasets
        lr0=0.001,             # Base learning rate
        lrf=0.01,              # Final learning rate fraction
        weight_decay=0.0005,   # Weight decay for regularization
        warmup_epochs=3.0,     # Gradual training warmup
        
        # Heavier Augmentations for weld defects
        hsv_h=0.015,
        hsv_s=0.7,
        hsv_v=0.4,
        degrees=15.0,
        translate=0.1,
        scale=0.5,
        flipud=0.5,
        fliplr=0.5,
        mosaic=1.0,            # High mosaic probability
        mixup=0.15,            # Mixup help generalize overlap/porosity
    )
    
    print("=" * 60)
    print("OPTIMIZED TRAINING COMPLETED")
    print(f"Optimized weights saved to: {os.path.abspath('runs/detect/weld_defect_optimized')}")
    print("=" * 60)
    
    return results

if __name__ == "__main__":
    DATA_YAML = r"c:\Users\abhin\OneDrive\Documents\Summer Internship\weld_defect_detection\data.yaml"
    
    train_optimized(
        data_yaml=DATA_YAML,
        model_name="yolov8s.pt", # Upgrade from Nano to Small
        epochs=50,              # Increase to 50 epochs
        batch_size=16,          # Safe for VRAM
        img_size=640,
        device=0
    )
