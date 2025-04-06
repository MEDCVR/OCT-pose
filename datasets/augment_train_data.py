import os
import random
import json
import numpy as np

from utils.augmentation import RandomFlip, RandomShift, RandomIntensity, RandomContrast, RandomOcclusion
from utils.vis_util import visualize_volume  # Assumes you have a visualization function
from utils.napari_visualization_test import visualize_in_napari
from annotation.util import load_npy

# Set global random seed for reproducibility
global_seed = 42
random.seed(global_seed)
np.random.seed(global_seed)

# Input directories (training volumes and labels)
train_data_dir = r"E:\pose-estimation\samples\train_data"
train_labels_dir = r"E:\pose-estimation\samples\train_labels"

# Output directories for augmented data and labels
aug_train_data_dir = r"E:\pose-estimation\samples\aug_train_data"
aug_train_labels_dir = r"E:\pose-estimation\samples\aug_train_labels_all"

# Number of augmentations to generate per original volume
num_augmentations = 3

# Prepare list for visualization samples
augmented_samples = []

# Traverse the train_data folder (assumes a two-level structure: date/category)
for date_folder in os.listdir(train_data_dir):
    data_date_path = os.path.join(train_data_dir, date_folder)
    label_date_path = os.path.join(train_labels_dir, date_folder)
    if not os.path.isdir(data_date_path):
        continue

    for category_folder in os.listdir(data_date_path):
        data_cat_path = os.path.join(data_date_path, category_folder)
        label_cat_path = os.path.join(label_date_path, category_folder)
        if not os.path.isdir(data_cat_path):
            continue

        # Create corresponding output directories for augmented samples
        aug_data_cat_path = os.path.join(aug_train_data_dir, date_folder, category_folder)
        aug_label_cat_path = os.path.join(aug_train_labels_dir, date_folder, category_folder)
        os.makedirs(aug_data_cat_path, exist_ok=True)
        os.makedirs(aug_label_cat_path, exist_ok=True)

        # Process each volume file (.npy) in the category folder
        for vol_file in os.listdir(data_cat_path):
            if not vol_file.endswith(".npy"):
                continue

            vol_path = os.path.join(data_cat_path, vol_file)
            print("Augmenting file: ", vol_path)

            orig_volume = np.load(vol_path)
            #print("REAL DATASET VOLUME: ", orig_volume.shape, orig_volume.min(), orig_volume.max())

            orig_volume = orig_volume / 255.0
            if len(orig_volume.shape) > 3:
                orig_volume = orig_volume.squeeze()
            orig_volume = np.transpose(orig_volume, (0, 2, 1))
            orig_volume = np.flip(orig_volume, axis=1)

            volume = load_npy(vol_path, downsample=True, is_28_slices=True)

            # volume = np.load(vol_path)

            # print("ORIGINAL VOLUME: ", volume.shape, volume.dtype, volume.min(), volume.max())
            # volume = volume / 255.0 
            # if len(volume.shape) > 3:
            #     volume = volume.squeeze()
            # volume = np.transpose(volume, (0, 2, 1))
            # volume = np.flip(volume, axis=1)
            

            if date_folder.lower() == "ismr":
                # For ISMR, filenames like "set1_2_artprev.npy" should map to "set1_2.json"
                base = "_".join(vol_file.split("_")[:2])
            else:
                # For other folders, assume filenames like "1_preview.npy" -> "1.json"
                base = vol_file.split("_")[0]
            label_file = base + ".json"
            label_path = os.path.join(label_cat_path, label_file)
            if not os.path.exists(label_path):
                print(f"Warning: Label file {label_path} not found for volume {vol_file}. Skipping.")
                continue

            # Save original volume and label to the augmented folders
            import shutil
            orig_vol_dest = os.path.join(aug_data_cat_path, f"orig_{vol_file}")
            shutil.copy2(vol_path, orig_vol_dest)
            print(f"Copied original volume to: {orig_vol_dest}")

            orig_label_dest = os.path.join(aug_label_cat_path, f"orig_{label_file}")
            shutil.copy2(label_path, orig_label_dest)
            print(f"Copied original label to: {orig_label_dest}")

            # Apply augmentation num_augmentations times for each volume
            for i in range(num_augmentations):

                with open(label_path, 'r') as fp:
                    data_json = json.load(fp)

                    labels = {"bbox0" : data_json["bbox0"],
                            "bbox1" : data_json["bbox1"],
                            "bbox2" : data_json["bbox2"],
                    }
                    #print("LABELS: ", labels)
                    keypoints = np.array(data_json["keypoints"])
                    keypoints = keypoints / data_json["volume_size"] * volume.shape
                    print("KEYPOINTS: ", keypoints)
            
                # Set seed based on global seed, file identity and augmentation index
                cur_seed = global_seed + (hash(vol_file) % 1000) + i
                random.seed(cur_seed)
                np.random.seed(cur_seed)

                # Create augmentation instances. For shift, we need to provide the volume shape.
                #flip_augment = RandomFlip()
                volume_shape = volume.shape
                shift_augment = RandomShift(volume_shape)
                intensity_augment = RandomIntensity()
                contrast_augment = RandomContrast()
                occlusion_augment = RandomOcclusion(num_occlusions_high=1)

                # Apply augmentations sequentially (each augmentation returns augmented volume and keypoints)
                aug_vol, aug_kp = volume.copy(), keypoints.copy()
                #print(f"Augmenting {aug_vol.shape} volume with {aug_kp} keypoints, type: {type(aug_kp)}...")
                #aug_vol, aug_kp = flip_augment(aug_vol, aug_kp)
                
                aug_vol, aug_kp, shift_amt = shift_augment(aug_vol, aug_kp)
                # Shift the bounding boxes by the shift_amt (dx, dy, dz)
                if shift_amt is not None:
                    dx, dy, dz = shift_amt
                    for bbox in labels.values():
                        bbox["x"] += dx
                        bbox["y"] += dy
                        bbox["z"] += dz
                    #print("Shifted keypoints: ", aug_kp)
                    #print("Shifted labels: ", labels)

                if shift_amt is not None:
                    dx, dy, dz = shift_amt
                    ratio_x = round(dx / aug_vol.shape[0] * orig_volume.shape[0])
                    ratio_y = round(dy / aug_vol.shape[1] * orig_volume.shape[1])
                    ratio_z = round(dz / aug_vol.shape[2] * orig_volume.shape[2])
                    
                    print(f"Shift ratio - X: {ratio_x:.4f}, Y: {ratio_y:.4f}, Z: {ratio_z:.4f}")
                    orig_volume_modified = shift_augment.shift_volume(orig_volume, ratio_x, ratio_y, ratio_z)

                # NOTICE ORIGINAL VOL IS USED!
                aug_vol, aug_kp = intensity_augment(orig_volume_modified, aug_kp)
                aug_vol, aug_kp = contrast_augment(aug_vol, aug_kp)
                aug_vol, aug_kp = occlusion_augment(aug_vol, aug_kp)

                # Save augmented volume and label.
                # New filenames: prefix "aug_i_" is added.
                aug_vol_filename = f"aug_{i}_{vol_file}"
                aug_label_filename = f"aug_{i}_{label_file}"
                
                # Visualize the augmented volume and keypoints immediately
                # print("volume shape: ", aug_vol.shape)
                # print("Keypoints: ", aug_kp)
                # visualize_in_napari(volume_data=aug_vol*255, keypoints=aug_kp, scale_factors=(15.876 * 40, 9.375, 13.481), sphere_radius=200)

                with open(os.path.join(aug_label_cat_path, aug_label_filename), 'w') as fp:
                    json.dump({
                        "bbox0": labels["bbox0"],
                        "bbox1": labels["bbox1"],
                        "bbox2": labels["bbox2"],
                        "keypoints": aug_kp.tolist(),
                        "volume_size": list(volume.shape)
                    }, fp)

                # Undo the earlier transformations and save:
                aug_vol = np.flip(aug_vol, axis=1)
                aug_vol = np.transpose(aug_vol, (0, 2, 1))
                aug_vol = aug_vol * 255.0
                aug_vol = np.expand_dims(aug_vol, axis=0)
                aug_vol = aug_vol.astype(np.uint8)

                print("AUGMENTED VOLUME: ", aug_vol.shape, aug_vol.dtype, aug_vol.min(), aug_vol.max())

                np.save(os.path.join(aug_data_cat_path, aug_vol_filename), aug_vol)

                print(f"Augmented {vol_file} -> {aug_vol_filename}")
                #print(np.load(os.path.join(aug_data_cat_path, aug_vol_filename)).shape)
                vis_augmented_volume = load_npy(os.path.join(aug_data_cat_path, aug_vol_filename), downsample=True, is_28_slices=True)
                #visualize_volume(vis_augmented_volume, aug_kp)
                

print("Augmentation complete. Saving augmented files in aug_train_data and aug_train_labels.")