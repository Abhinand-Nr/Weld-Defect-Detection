import os
import shutil
import random
from collections import Counter

def split_dataset(image_dir, label_dir, output_dir, train_ratio=0.70, val_ratio=0.15, test_ratio=0.15, seed=42):
    """
    Splits the raw dataset into Train, Val, and Test folders with matching YOLO structure.
    
    Inputs:
        image_dir (str): Path to raw images folder.
        label_dir (str): Path to raw labels folder.
        output_dir (str): Root path where structured splits will be saved.
        train_ratio (float): Ratio of images for training.
        val_ratio (float): Ratio of images for validation.
        test_ratio (float): Ratio of images for testing.
        seed (int): Random seed for reproducibility.
        
    Outputs:
        Creates directories and copies files. Reports file distribution.
    """
    assert abs((train_ratio + val_ratio + test_ratio) - 1.0) < 1e-9, "Split ratios must sum to 1.0"
    
    # Set seed for reproducibility
    random.seed(seed)
    
    print("=" * 60)
    print("STARTING DATASET SPLIT & STRUCTURING")
    print("=" * 60)
    
    # 1. Define Output Directory Structure
    splits = ["train", "val", "test"]
    subdirs = ["images", "labels"]
    
    for split in splits:
        for subdir in subdirs:
            path = os.path.join(output_dir, subdir, split)
            os.makedirs(path, exist_ok=True)
            
    # 2. Gather matching image-label base keys
    image_exts = ('.jpg', '.jpeg', '.png')
    raw_images = {os.path.splitext(f)[0]: f for f in os.listdir(image_dir) if f.lower().endswith(image_exts)}
    raw_labels = {os.path.splitext(f)[0]: f for f in os.listdir(label_dir) if f.lower().endswith('.txt') and f != "classes.txt"}
    
    # We only split keys that exist in both images and labels
    matching_keys = sorted(list(set(raw_images.keys()).intersection(set(raw_labels.keys()))))
    
    print(f"Total matching images and labels available: {len(matching_keys)}")
    
    # 3. Shuffle and Partition
    random.shuffle(matching_keys)
    
    total_samples = len(matching_keys)
    train_end = int(total_samples * train_ratio)
    val_end = train_end + int(total_samples * val_ratio)
    
    split_keys = {
        "train": matching_keys[:train_end],
        "val": matching_keys[train_end:val_end],
        "test": matching_keys[val_end:]
    }
    
    # 4. Copy Files to Respective Splits
    copy_counts = {"train": 0, "val": 0, "test": 0}
    
    for split, keys in split_keys.items():
        print(f"\nProcessing {split} split ({len(keys)} items)...")
        for key in keys:
            img_file = raw_images[key]
            lbl_file = raw_labels[key]
            
            # Source paths
            src_img = os.path.join(image_dir, img_file)
            src_lbl = os.path.join(label_dir, lbl_file)
            
            # Destination paths
            dest_img = os.path.join(output_dir, "images", split, img_file)
            dest_lbl = os.path.join(output_dir, "labels", split, lbl_file)
            
            # Copy
            shutil.copy2(src_img, dest_img)
            shutil.copy2(src_lbl, dest_lbl)
            
            copy_counts[split] += 1
            
    # 5. Also copy classes.txt to output labels folder for convenience
    src_classes = os.path.join(label_dir, "classes.txt")
    if os.path.exists(src_classes):
        shutil.copy2(src_classes, os.path.join(output_dir, "labels", "classes.txt"))
        print("\nCopied classes.txt to output labels root.")

    print("\n" + "=" * 60)
    print("DATASET SPLITTING COMPLETED")
    print("=" * 60)
    print(f"Summary of Copies:")
    for split in splits:
        count = copy_counts[split]
        pct = (count / total_samples) * 100
        print(f"  - {split.capitalize()}: {count} files ({pct:.1f}%)")
    print("=" * 60)

if __name__ == "__main__":
    IMAGE_DIR = r"c:\Users\abhin\OneDrive\Documents\Summer Internship\weld_defect_detection\data\raw\IMAGES"
    LABEL_DIR = r"c:\Users\abhin\OneDrive\Documents\Summer Internship\weld_defect_detection\data\raw\LABEL"
    OUTPUT_DIR = r"c:\Users\abhin\OneDrive\Documents\Summer Internship\weld_defect_detection\data\processed"
    
    # Split 70% Train, 15% Val, 15% Test
    split_dataset(IMAGE_DIR, LABEL_DIR, OUTPUT_DIR, train_ratio=0.70, val_ratio=0.15, test_ratio=0.15, seed=42)
