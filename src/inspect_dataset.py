import os
import cv2
import pandas as pd
from collections import Counter

def inspect_dataset(image_dir, label_dir, classes_file):
    """
    Analyzes the weld defect dataset to verify integrity, check labels,
    and report class distributions.
    
    Inputs:
        image_dir (str): Path to folder containing image files.
        label_dir (str): Path to folder containing YOLO format txt label files.
        classes_file (str): Path to classes.txt mapping index to name.
        
    Outputs:
        Prints a detailed report and returns statistics.
    """
    print("=" * 60)
    print("STARTING DATASET INSPECTION & INTEGRITY CHECK")
    print("=" * 60)
    
    # 1. Load Classes
    if not os.path.exists(classes_file):
        raise FileNotFoundError(f"Classes file not found at: {classes_file}")
        
    with open(classes_file, "r") as f:
        classes = [line.strip() for line in f if line.strip()]
    
    print(f"Loaded {len(classes)} classes:")
    for idx, class_name in enumerate(classes):
        print(f"  Class {idx}: {class_name}")
    print("-" * 60)

    # 2. Match Images and Labels
    image_files = {os.path.splitext(f)[0]: f for f in os.listdir(image_dir) if f.lower().endswith(('.jpg', '.jpeg', '.png'))}
    label_files = {os.path.splitext(f)[0]: f for f in os.listdir(label_dir) if f.lower().endswith('.txt') and f != "classes.txt"}
    
    all_keys = set(image_files.keys()).union(set(label_files.keys()))
    
    corrupt_images = []
    missing_labels = []
    missing_images = []
    out_of_bounds_coords = []
    invalid_class_ids = []
    
    class_counter = Counter()
    image_resolutions = []
    annotated_instances = 0
    total_images_scanned = 0

    for key in all_keys:
        img_name = image_files.get(key)
        lbl_name = label_files.get(key)
        
        # Check matching mismatch
        if img_name and not lbl_name:
            missing_labels.append(img_name)
            # YOLO allows images without label files (background images)
            # but we flag it for the user to confirm.
            continue
        if lbl_name and not img_name:
            missing_images.append(lbl_name)
            continue
            
        # Verify Image Loading and Dimensions
        img_path = os.path.join(image_dir, img_name)
        img = cv2.imread(img_path)
        if img is None:
            corrupt_images.append(img_name)
            continue
            
        h, w, c = img.shape
        image_resolutions.append((w, h))
        total_images_scanned += 1
        
        # Parse Bounding Boxes
        lbl_path = os.path.join(label_dir, lbl_name)
        with open(lbl_path, "r") as f:
            lines = f.readlines()
            
        for line_num, line in enumerate(lines, 1):
            parts = line.strip().split()
            if not parts:
                continue
            
            if len(parts) != 5:
                print(f"[Warning] Invalid line format in {lbl_name}:{line_num} - '{line.strip()}'")
                continue
                
            try:
                class_id = int(parts[0])
                x_c, y_c, bbox_w, bbox_h = map(float, parts[1:])
            except ValueError:
                print(f"[Warning] Non-numeric values in {lbl_name}:{line_num} - '{line.strip()}'")
                continue
                
            # Class ID validation
            if class_id < 0 or class_id >= len(classes):
                invalid_class_ids.append((lbl_name, line_num, class_id))
                continue
                
            # Coordinate bounds validation [0, 1]
            if not (0 <= x_c <= 1 and 0 <= y_c <= 1 and 0 <= bbox_w <= 1 and 0 <= bbox_h <= 1):
                out_of_bounds_coords.append((lbl_name, line_num, [x_c, y_c, bbox_w, bbox_h]))
                continue
                
            class_name = classes[class_id]
            class_counter[class_name] += 1
            annotated_instances += 1

    # 3. Report Results
    print(f"Summary Statistics:")
    print(f"  Total Images Scanned:     {total_images_scanned}")
    print(f"  Total Defect Instances:   {annotated_images if 'annotated_images' in locals() else annotated_instances}")
    print(f"  Corrupt/Unreadable Images: {len(corrupt_images)}")
    print(f"  Images Missing Labels:    {len(missing_labels)}")
    print(f"  Labels Missing Images:    {len(missing_images)}")
    print(f"  Invalid Class IDs Found:  {len(invalid_class_ids)}")
    print(f"  Out-of-Bounds Coordinates: {len(out_of_bounds_coords)}")
    print("-" * 60)
    
    if corrupt_images:
        print(f"Corrupt Images: {corrupt_images}")
    if missing_images:
        print(f"Labels Missing Corresponding Images: {missing_images}")
    if invalid_class_ids:
        print(f"Invalid Class IDs (Label, Line, ID): {invalid_class_ids[:10]}...")
    if out_of_bounds_coords:
        print(f"Out-of-bounds Coordinates (Label, Line, Coords): {out_of_bounds_coords[:10]}...")
        
    print("\nDefect Class Distribution:")
    df_dist = pd.DataFrame(class_counter.items(), columns=["Class Name", "Instance Count"])
    df_dist["Percentage (%)"] = (df_dist["Instance Count"] / annotated_instances * 100).round(2)
    df_dist = df_dist.sort_values(by="Instance Count", ascending=False).reset_index(drop=True)
    print(df_dist.to_string())
    
    # Calculate average image resolutions
    if image_resolutions:
        widths, heights = zip(*image_resolutions)
        avg_w = sum(widths) / len(widths)
        avg_h = sum(heights) / len(heights)
        unique_resolutions = set(image_resolutions)
        print(f"\nImage Geometry Info:")
        print(f"  Average Dimensions: {avg_w:.1f} x {avg_h:.1f}")
        print(f"  Unique Sizes Found: {len(unique_resolutions)}")
        if len(unique_resolutions) <= 5:
            print(f"  Distinct Resolutions: {unique_resolutions}")
            
    print("=" * 60)
    print("INSPECTION COMPLETE")
    print("=" * 60)
    
    return {
        "total_images": total_images_scanned,
        "total_instances": annotated_instances,
        "class_counts": dict(class_counter),
        "corrupt_count": len(corrupt_images),
        "missing_labels_count": len(missing_labels)
    }

if __name__ == "__main__":
    # Configure absolute paths to point to workspace dataset
    IMAGE_DIR = r"c:\Users\abhin\OneDrive\Documents\Summer Internship\weld_defect_detection\data\raw\IMAGES"
    LABEL_DIR = r"c:\Users\abhin\OneDrive\Documents\Summer Internship\weld_defect_detection\data\raw\LABEL"
    CLASSES_FILE = r"c:\Users\abhin\OneDrive\Documents\Summer Internship\weld_defect_detection\data\raw\LABEL\classes.txt"
    
    inspect_dataset(IMAGE_DIR, LABEL_DIR, CLASSES_FILE)
