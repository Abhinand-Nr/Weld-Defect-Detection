import os
from ultralytics import YOLO

def continue_training(data_yaml, base_weights, epochs=50, batch_size=16, img_size=640, device=0):
    """
    Extends model training by loading the best weights from the previous run
    and continuing training with a lower learning rate for more epochs.
    """
    print("=" * 60)
    print("RESUMING / EXTENDING YOLOv8 WELD DEFECT TRAINING")
    print("=" * 60)
    print(f"Dataset Config:  {data_yaml}")
    print(f"Base Weights:    {base_weights}")
    print(f"Additional Epochs: {epochs}")
    print(f"Batch Size:      {batch_size}")
    print("-" * 60)
    
    if not os.path.exists(base_weights):
        raise FileNotFoundError(f"Base weights not found at: {base_weights}")
        
    # 1. Load the model from the best weights of the previous run
    # This initializes the model architecture and loads the trained parameters.
    print(f"Loading best checkpoint weights from {base_weights}...")
    model = YOLO(base_weights)
    
    # 2. Train the model further
    # We lower the starting learning rate (lr0=0.0001) to prevent the optimizer
    # from taking steps that are too large, which would destabilize the pre-learned features.
    results = model.train(
        data=data_yaml,
        epochs=epochs,
        batch=batch_size,
        imgsz=img_size,
        device=device,
        val=True,
        save=True,
        project="runs/detect",
        name="weld_defect_extended",
        exist_ok=True,
        seed=42,
        
        # Optimization Tuning for fine-tuning:
        optimizer="AdamW",
        lr0=0.0001,            # 10x lower than initial 0.001
        lrf=0.01,
        weight_decay=0.0005,
        
        # Keep augmentations active so it continues to generalize
        hsv_h=0.015,
        hsv_s=0.7,
        hsv_v=0.4,
        degrees=15.0,
        translate=0.1,
        scale=0.5,
        flipud=0.5,
        fliplr=0.5,
        mosaic=1.0,
        mixup=0.15,
    )
    
    print("=" * 60)
    print("EXTENDED TRAINING COMPLETED")
    print(f"Extended weights saved to: {os.path.abspath('runs/detect/weld_defect_extended')}")
    print("=" * 60)
    
    return results

if __name__ == "__main__":
    DATA_YAML = r"c:\Users\abhin\OneDrive\Documents\Summer Internship\weld_defect_detection\data.yaml"
    BASE_WEIGHTS = r"c:\Users\abhin\OneDrive\Documents\Summer Internship\weld_defect_detection\models\best.pt"
    
    continue_training(
        data_yaml=DATA_YAML,
        base_weights=BASE_WEIGHTS,
        epochs=50,          # Train for 50 more epochs (100 total)
        batch_size=16,
        img_size=640,
        device=0
    )
