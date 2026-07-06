import os
from ultralytics import YOLO

def evaluate_model(weights_path, data_yaml):
    """
    Evaluates a trained YOLOv8 model on the validation split specified in data.yaml.
    
    Inputs:
        weights_path (str): Path to trained best.pt weights.
        data_yaml (str): Path to data.yaml dataset config.
        
    Outputs:
        Prints detailed evaluation metrics and returns results.
    """
    print("=" * 60)
    print("STARTING YOLOv8 MODEL EVALUATION")
    print("=" * 60)
    print(f"Weights Path:   {weights_path}")
    print(f"Dataset Config: {data_yaml}")
    print("-" * 60)
    
    if not os.path.exists(weights_path):
        raise FileNotFoundError(f"Model weights not found at: {weights_path}")
        
    # 1. Load the trained model
    print("Loading model weights...")
    model = YOLO(weights_path)
    
    # 2. Run validation
    # split='val' is default, which runs evaluation on the validation set.
    print("Running validation inference...")
    metrics = model.val(data=data_yaml, split='val')
    
    # 3. Extract and display key performance metrics
    print("\n" + "=" * 60)
    print("VAL METRICS RESULTS SUMMARY")
    print("=" * 60)
    
    # Mean metrics across all classes
    mean_precision = metrics.results_dict.get('metrics/precision(B)', 0.0)
    mean_recall = metrics.results_dict.get('metrics/recall(B)', 0.0)
    map50 = metrics.results_dict.get('metrics/mAP50(B)', 0.0)
    map50_95 = metrics.results_dict.get('metrics/mAP50-95(B)', 0.0)
    
    print(f"Mean Metrics:")
    print(f"  Precision (P):       {mean_precision:.4f} (Ability to avoid false positives)")
    print(f"  Recall (R):          {mean_recall:.4f} (Ability to find all defects)")
    print(f"  F1-Score:            {(2 * mean_precision * mean_recall) / (mean_precision + mean_recall + 1e-9):.4f}")
    print(f"  mAP@0.5:             {map50:.4f} (Mean AP at IoU threshold 0.5)")
    print(f"  mAP@0.5:0.95:        {map50_95:.4f} (Mean AP averaged over IoU 0.5 to 0.95)")
    print("-" * 60)
    
    # Per-class metrics
    print("Per-Class Metrics:")
    class_names = model.names
    
    # Get per-class AP at 0.5 and 0.5:0.95
    ap50 = metrics.box.ap50
    ap = metrics.box.ap
    p = metrics.box.p
    r = metrics.box.r
    
    for idx, name in class_names.items():
        # AP list is ordered by class index
        class_p = p[idx]
        class_r = r[idx]
        class_ap50 = ap50[idx]
        class_ap95 = ap[idx]
        class_f1 = (2 * class_p * class_r) / (class_p + class_r + 1e-9)
        
        print(f"  Class {idx} ({name}):")
        print(f"    Precision:  {class_p:.4f}")
        print(f"    Recall:     {class_r:.4f}")
        print(f"    F1-Score:   {class_f1:.4f}")
        print(f"    mAP@0.5:    {class_ap50:.4f}")
        print(f"    mAP@0.95:   {class_ap95:.4f}")
        print()
        
    print("=" * 60)
    print("EVALUATION COMPLETE")
    print("=" * 60)
    
    return metrics

if __name__ == "__main__":
    # Point to best weights from our training run
    WEIGHTS_PATH = r"c:\Users\abhin\OneDrive\Documents\Summer Internship\runs\detect\runs\detect\weld_defect_run\weights\best.pt"
    DATA_YAML = r"c:\Users\abhin\OneDrive\Documents\Summer Internship\weld_defect_detection\data.yaml"
    
    evaluate_model(WEIGHTS_PATH, DATA_YAML)
