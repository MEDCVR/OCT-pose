import numpy as np
import os
import glob
import shutil


def copy_structure_and_files(src, dst):

    for root, dirs, files in os.walk(src):
        # Create the same directory structure in the destination
        for dir in dirs:
            os.makedirs(os.path.join(dst, os.path.relpath(os.path.join(root, dir), src)), exist_ok=True)

        # Copy only .npy files containing 'artprev' or 'preview'
        for file in files:
            if file.endswith('.npy') and ('artprev' in file or 'preview' in file):
                src_file = os.path.join(root, file)
                dst_file = os.path.join(dst, os.path.relpath(src_file, src))
                shutil.copy2(src_file, dst_file)


def generate_artprev(path):
    npy_files = glob.glob(os.path.join(base_path, '**', '*.npy'), recursive=True)

    # Ensure no artprev files are present
    # for npy_file in npy_files:
    #     if 'artprev' in npy_file:
    #         try:
    #             print("Removing: ", npy_file)
    #             os.remove(npy_file)
    #         except FileNotFoundError:
    #             continue

    npy_files = glob.glob(os.path.join(base_path, '**', '*.npy'), recursive=True)
    npy_files = [f for f in npy_files if 'artprev' not in f]
    for npy_file in npy_files:
        preview_file = npy_file.replace('.npy', '_artprev.npy')
        if not os.path.exists(preview_file):
            print("Loading: ", npy_file)

            data = np.load(npy_file)

            # Assuming 'data' is your numpy array of shape (1, 1096, 1936, 1152)
            num_slices = 28  # Total number of slices you want to sample

            # Keep the last two slices explicitly
            last_two_slices = [data.shape[1] - 1]

            # Calculate how many slices to take from the remaining part (excluding the last two slices)
            remaining_slices = num_slices - len(last_two_slices)

            # Evenly space the remaining slices from the first slice (index 0) to second-to-last slice (index -3)
            remaining_indices = np.linspace(0, data.shape[1] - 3, remaining_slices, dtype=int)

            # Combine the evenly spaced slices with the last two slices
            all_indices = np.concatenate([remaining_indices, last_two_slices])

            # Slice the data using the generated indices
            data = data[:, all_indices, :, :]

            print("Creating: ", preview_file)
            np.save(preview_file, data)


if __name__ == "__main__":
    base_path = "/Volumes/Crucial X9/pose-estimation/Gripper/May 22/out_of_view/"
    generate_artprev(base_path)

    # base_path = "/Volumes/Crucial X9/pose-estimation/Gripper/"
    # new_base_path = "/Volumes/Crucial X9/pose-estimation/data/"
    # copy_structure_and_files(base_path, new_base_path)