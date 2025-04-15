import os
import re

# # # Folder containing the .npy files
# folder = r"C:\Users\water\Downloads\OneDrive_2_3-16-2025\elbow_movement\elbow_movement"

# # Regex pattern to capture the number before the '.npy' extension
# pattern = re.compile(r'.*?_(\d+)\.npy$', re.IGNORECASE)

# for filename in os.listdir(folder):
#     if filename.endswith('.npy'):
#         match = pattern.match(filename)
#         if match:
#             number = match.group(1)
#             new_filename = f"{number}_preview.npy"
#             old_path = os.path.join(folder, filename)
#             new_path = os.path.join(folder, new_filename)
#             os.rename(old_path, new_path)
#             print(f"Renamed: {filename} -> {new_filename}")
#         else:
#             print(f"Skipped (pattern not matched): {filename}")


# # Folder containing the .json files
folder = r"C:\Users\water\Downloads\OneDrive_2_3-16-2025\elbow-motion-labels\elbow-motion"

# Regex pattern to capture the number in 'samples_jaw_preview_<number>.json'
pattern = re.compile(r'samples_(\d+)\.json$', re.IGNORECASE)

for filename in os.listdir(folder):
    if filename.endswith('.json'):
        match = pattern.match(filename)
        if match:
            number = match.group(1)
            new_filename = f"{number}.json"
            old_path = os.path.join(folder, filename)
            new_path = os.path.join(folder, new_filename)
            os.rename(old_path, new_path)
            print(f"Renamed: {filename} -> {new_filename}")
        else:
            print(f"Skipped (pattern not matched): {filename}")