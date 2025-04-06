# Python
import os
import random
import shutil
import matplotlib.pyplot as plt

# Set the random seed for reproducibility
random_seed = 42
random.seed(random_seed)

# Define source and destination root directories for volumes
src_root = r"E:\pose-estimation\samples\data"
train_root = r"E:\pose-estimation\samples\train_data"
val_root = r"E:\pose-estimation\samples\val_data"  # New validation directory
test_root = r"E:\pose-estimation\samples\test_data"

# Define source and destination root directories for labels
labels_root = r"E:\pose-estimation\samples\labels_all"
train_labels_root = r"E:\pose-estimation\samples\train_labels"
val_labels_root = r"E:\pose-estimation\samples\val_labels_all"  # New validation labels directory
test_labels_root = r"E:\pose-estimation\samples\test_labels"

# Split ratios
train_ratio = 0.70  # Reduced to accommodate validation set
val_ratio = 0.15    # New validation ratio
test_ratio = 0.15   # Explicit test ratio (was implicitly 0.15 before)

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
        
        # Calculate split indices
        train_split_idx = int(len(volume_files) * train_ratio)
        val_split_idx = int(len(volume_files) * (train_ratio + val_ratio))
        
        # Split into three sets
        train_files = volume_files[:train_split_idx]
        val_files = volume_files[train_split_idx:val_split_idx]
        test_files = volume_files[val_split_idx:]
        
        # Define corresponding destination directories for volumes, preserving the structure
        train_dest_dir = os.path.join(train_root, date_folder, category_folder)
        val_dest_dir = os.path.join(val_root, date_folder, category_folder)
        test_dest_dir = os.path.join(test_root, date_folder, category_folder)
        
        os.makedirs(train_dest_dir, exist_ok=True)
        os.makedirs(val_dest_dir, exist_ok=True)
        os.makedirs(test_dest_dir, exist_ok=True)
        
        # Define corresponding destination directories for labels
        train_label_dest_dir = os.path.join(train_labels_root, date_folder, category_folder)
        val_label_dest_dir = os.path.join(val_labels_root, date_folder, category_folder)
        test_label_dest_dir = os.path.join(test_labels_root, date_folder, category_folder)
        
        os.makedirs(train_label_dest_dir, exist_ok=True)
        os.makedirs(val_label_dest_dir, exist_ok=True)
        os.makedirs(test_label_dest_dir, exist_ok=True)
        
        # Copy train files and their corresponding labels
        for file in train_files:
            # Copy volume (.npy file)
            src_file = os.path.join(cat_path, file)
            dst_file = os.path.join(train_dest_dir, file)
            shutil.copy2(src_file, dst_file)
            
            # Derive label filename (.json) and copy label file
            label_name = os.path.splitext(file)[0]
            for suffix in ["_preview", "_artprev"]:
                if label_name.endswith(suffix):
                    label_name = label_name[:-len(suffix)]
            label_file = label_name + ".json"
            src_label = os.path.join(labels_root, date_folder, category_folder, label_file)
            dst_label = os.path.join(train_label_dest_dir, label_file)
            if os.path.exists(src_label):
                shutil.copy2(src_label, dst_label)
            else:
                print(f"Warning: Label file {src_label} does not exist.")
        
        # Copy validation files and their corresponding labels
        for file in val_files:
            # Copy volume (.npy file)
            src_file = os.path.join(cat_path, file)
            dst_file = os.path.join(val_dest_dir, file)
            shutil.copy2(src_file, dst_file)
            
            # Derive label filename (.json) and copy label file
            label_name = os.path.splitext(file)[0]
            for suffix in ["_preview", "_artprev"]:
                if label_name.endswith(suffix):
                    label_name = label_name[:-len(suffix)]
            label_file = label_name + ".json"
            src_label = os.path.join(labels_root, date_folder, category_folder, label_file)
            dst_label = os.path.join(val_label_dest_dir, label_file)
            if os.path.exists(src_label):
                shutil.copy2(src_label, dst_label)
            else:
                print(f"Warning: Label file {src_label} does not exist.")
        
        # Copy test files and their corresponding labels
        for file in test_files:
            # Copy volume (.npy file)
            src_file = os.path.join(cat_path, file)
            dst_file = os.path.join(test_dest_dir, file)
            shutil.copy2(src_file, dst_file)
            
            # Derive label filename (.json) and copy label file
            label_name = os.path.splitext(file)[0]
            for suffix in ["_preview", "_artprev"]:
                if label_name.endswith(suffix):
                    label_name = label_name[:-len(suffix)]
            label_file = label_name + ".json"
            src_label = os.path.join(labels_root, date_folder, category_folder, label_file)
            dst_label = os.path.join(test_label_dest_dir, label_file)
            if os.path.exists(src_label):
                shutil.copy2(src_label, dst_label)
            else:
                print(f"Warning: Label file {src_label} does not exist.")
        
        # Count .npy files (assuming each volume is saved as a .npy file)
        count = len(volume_files)
        category_counts[category_folder] = category_counts.get(category_folder, 0) + count
        
        print(f"   [{cat_idx}/{total_categories}] Processed category: {category_folder} with {count} volumes " +
              f"(Train: {len(train_files)}, Val: {len(val_files)}, Test: {len(test_files)})")
    print()  # Blank line for readability between date folders

print("Data splitting complete.")

# Plot: individual categories (optional)
categories = list(category_counts.keys())
counts = list(category_counts.values())
total_count = sum(counts)
print("Total volumes count:", total_count)

plt.figure(figsize=(10, 6))
plt.bar(categories, counts, color='skyblue')
plt.xlabel("Category")
plt.ylabel("Number of Volumes")
plt.title("Volumes per Category")
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()