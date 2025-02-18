# Python
import os
import random
import shutil
import matplotlib.pyplot as plt

# Set the random seed for reproducibility
random_seed = 42
random.seed(random_seed)

# Define source and destination root directories
src_root = r"E:\pose-estimation\datasets\data"
train_root = r"E:\pose-estimation\datasets\train_data"
test_root = r"E:\pose-estimation\datasets\test_data"

# Split ratio
train_ratio = 0.85

# Dictionary to hold the count of volumes per category
category_counts = {}

# Get list of date folders and total count for progress
date_folders = [d for d in os.listdir(src_root) if os.path.isdir(os.path.join(src_root, d))]
total_dates = len(date_folders)

print(f"Starting split process for {total_dates} date folders...\n")

# Loop through each date folder with progress logging
for date_idx, date_folder in enumerate(date_folders, start=1):
    date_path = os.path.join(src_root, date_folder)
    print(f"[{date_idx}/{total_dates}] Processing date folder: {date_folder}")
    
    # Loop through category subfolders in each date folder
    category_folders = [c for c in os.listdir(date_path) if os.path.isdir(os.path.join(date_path, c))]
    total_categories = len(category_folders)
    for cat_idx, category_folder in enumerate(category_folders, start=1):
        cat_path = os.path.join(date_path, category_folder)
        # List all .npy files in the current category folder
        volume_files = [f for f in os.listdir(cat_path) if f.endswith(".npy")]
        # Shuffle files deterministically
        random.shuffle(volume_files)
        # Calculate split index
        split_idx = int(len(volume_files) * train_ratio)
        train_files = volume_files[:split_idx]
        test_files = volume_files[split_idx:]
        
        # Define corresponding destination directories, preserving the structure
        train_dest_dir = os.path.join(train_root, date_folder, category_folder)
        test_dest_dir = os.path.join(test_root, date_folder, category_folder)
        
        os.makedirs(train_dest_dir, exist_ok=True)
        os.makedirs(test_dest_dir, exist_ok=True)
        
        # Copy train files
        for file in train_files:
            src_file = os.path.join(cat_path, file)
            dst_file = os.path.join(train_dest_dir, file)
            shutil.copy2(src_file, dst_file)
        
        # Copy test files
        for file in test_files:
            src_file = os.path.join(cat_path, file)
            dst_file = os.path.join(test_dest_dir, file)
            shutil.copy2(src_file, dst_file)
        
        # Count .npy files (assuming each volume is saved as a .npy file)
        count = len(volume_files)
        category_counts[category_folder] = category_counts.get(category_folder, 0) + count
        
        print(f"   [{cat_idx}/{total_categories}] Processed category: {category_folder} with {count} volumes")
    print()  # Blank line for readability between date folders

print("Data splitting complete.")

# First plot: individual categories
categories = list(category_counts.keys())
counts = list(category_counts.values())
total_count = sum(counts)
print("Total volumes count:", total_count)