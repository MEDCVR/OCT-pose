import os
from utils.oct_to_pt import process_npy_file
from utils.pt_to_OCT import list_ply_files, resize_and_save_ply_as_npy
from utils.visualize_synthetic_OCT import visualize_volume

###############################################################################
# Ensure /GAN_data/ folder's "fake" and "real" have subfolders called
# ["Bot1", "Bot2", "Side1", "Side2", "Top1", "Top2"].
#
# If not, automatically create them.
###############################################################################


def make_dir(directory_path: str):
    # Creating subfolders in the specified directory
    for subfolder in ["Bot1", "Bot2", "Side1", "Side2", "Top1", "Top2"]:
        subfolder_path = os.path.join(directory_path, subfolder)

        # Check if the subfolder already exists, and create it if not
        if not os.path.exists(subfolder_path):
            os.makedirs(subfolder_path)
            print(f"Subfolder '{subfolder}' created in '{directory_path}'")


# Loop through files in the directory
real_folder_path = "./GAN_data/real/"
fake_folder_path = "./GAN_data/fake/"
ply_folder_path = "./GAN_data/ply/"

make_dir(fake_folder_path)
make_dir(ply_folder_path)

###############################################################################
# Convert the /GAN_data/real/ volumes into point clouds in /GAN_data/ply/
###############################################################################


def generate_point_clouds(real_folder_path: str):
    # Convert the real numpy OCT volumes to scaled OCT point clouds
    for root, dirs, files in os.walk(real_folder_path):
        for filename in files:
            real_data_path = os.path.join(root, filename)
            save_ply_data_path = real_data_path.replace("real", "ply").replace(".npy", ".ply")
            process_npy_file(real_data_path, save_ply_data_path, display_point_cloud=False)


generate_point_clouds(real_folder_path)

###############################################################################
# Convert /GAN_data/ply/ point clouds into fake OCT volumes in /GAN_data/fake/
###############################################################################


def generate_fake_data():
    source_ply_folder = './GAN_data/ply/'
    destination_npy_folder = './GAN_data/fake/'

    # Create list all .ply files in the source folder and its subfolders
    ply_files_list = list_ply_files(source_ply_folder)

    # Determine the maximum shape
    max_shape = (157, 277, 165)  # Obtained from our real OCT volumes

    # Convert .ply file to .npy in corresponding folder in destination directory
    for source_ply_file in ply_files_list:

        # Resize and save the .ply file as .npy
        resize_and_save_ply_as_npy(source_ply_file, max_shape, from_stl=False)


generate_fake_data()

###############################################################################
# Check what the real and its corresponding fake volume look like
###############################################################################

visualize_volume("./GAN_data/fake/Bot1/set2_2.npy", fake=True)
visualize_volume("./GAN_data/real/Bot1/set2_2.npy", fake=False)
