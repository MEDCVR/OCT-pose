import json
import os
import numpy as np
from torch.utils.data import Dataset
import tqdm
from scipy.ndimage import zoom
import matplotlib.pyplot as plt
from PIL import Image
from utils.preprocessing import adjust_black_white_levels


class RealDatasetMIP(Dataset):
    def __init__(self, data_root, black_threshold = 130/255, white_threshold = 180/255, transform=None):
        self.data_root = data_root
        self.transform = transform
        self.black_threshold = black_threshold if black_threshold else 130/255
        self.white_threshold = white_threshold
        
        self.data = []
        self._load_data()

    def __getitem__(self, idx):
        volume_path = self.data[idx]
        return self.get_item(volume_path)

    def get_item(self, volume_path):

        metadata_path = volume_path.replace("data", "labels_all").replace("_artprev", "").replace("_preview", "").replace(".npy", ".json")

        volume = np.load(volume_path, allow_pickle=True) / 255.0
        if len(volume.shape) > 3:
            volume = volume.squeeze()

        # print(volume.shape) # (28, 1936, 1152)
        
        volume = np.transpose(volume, (0, 2, 1))
        volume = np.flip(volume, axis=1) # Flip along the height axis so gripper turns upside down
        # print(volume.shape) # (28, 1152, 1936)
        volume[:, -10:, :] = 0  # Remove the noise at the top of volume
        #volume[:, 580:680, :] = 0 # Remove the nyquist noise
        
        volume = self.generate_standard_mip(volume)
        volume = adjust_black_white_levels(volume, self.black_threshold, self.white_threshold)

        with open(metadata_path, "r") as f:
            data_json = json.load(f)
            keypoints = np.array(data_json["keypoints"])
            labels = keypoints / data_json["volume_size"] * volume.shape

        if self.transform:
            return self.transform(volume, labels, volume_path)
        return volume, labels

    def generate_standard_mip(self, volume):
        # Generate MIP images from different views
        # Top view MIP (XY plane, projection along Z-axis)
        mip_top_view = np.max(volume, axis=0)  # Shape will be (1152, 1936)

        # Side view MIP (YZ plane, projection along X-axis)
        mip_side_view = np.max(volume, axis=1)  # Shape will be (28, 1936)

        # Front view MIP (XZ plane, projection along Y-axis)
        mip_front_view = np.max(volume, axis=2)  # Shape will be (28, 1152)

        # Resize MIP images to 224x224
        mip_top_view_resized = self.resize_image(mip_top_view, new_shape=(224, 224))
        mip_side_view_resized = self.resize_image(mip_side_view, new_shape=(224, 224))
        mip_front_view_resized = self.resize_image(mip_front_view, new_shape=(224, 224))

        # Stack the MIP images along the last axis to create a (224, 224, 3) image
        mip_stack = np.stack([
            mip_top_view_resized,
            mip_side_view_resized,
            mip_front_view_resized
        ], axis=-1)

        #mip_stack = (mip_stack*255).astype(np.uint8)
        mip_stack = mip_stack.astype(np.float32)
        return mip_stack # numpy array of shape (224, 224, 3), float32

    def resize_image(self, image, new_shape=(224, 224)):
        zoom_factors = (new_shape[0] / image.shape[0], new_shape[1] / image.shape[1])
        resized_image = zoom(image, zoom_factors)
        return resized_image

    @staticmethod
    def visualize_mip_views(mip_stack, save_path='mip_combined_resized.png'):
        # Save the stacked MIP image as a 3-channel PNG (already in grayscale channels)
        mip_combined_image = Image.fromarray((mip_stack * 255).astype(np.uint8))
        mip_combined_image.save(save_path)

        # Optionally, display the resized and stacked images
        plt.figure(figsize=(12, 4))

        # Extract individual channels from mip_stack (assuming it is already (224, 224, 3))
        mip_top_view_resized = mip_stack[:, :, 0]
        mip_side_view_resized = mip_stack[:, :, 1]
        mip_front_view_resized = mip_stack[:, :, 2]

        plt.subplot(1, 3, 1)
        plt.imshow(mip_top_view_resized, cmap='gray')
        plt.title('Top View (XY)')
        plt.axis('off')

        plt.subplot(1, 3, 2)
        plt.imshow(mip_side_view_resized, cmap='gray')
        plt.title('Side View (YZ)')
        plt.axis('off')

        plt.subplot(1, 3, 3)
        plt.imshow(mip_front_view_resized, cmap='gray')
        plt.title('Front View (XZ)')
        plt.axis('off')

        plt.show()

    def __len__(self):
        return len(self.data)

    def get_input_size(self):
        volume_shape = self.__getitem__(0)[0].shape
        return volume_shape[-3:]

    def _load_data(self):
        for root, dirs, files in os.walk(self.data_root):
            for file in files:
                if file.endswith('.npy'):
                    self.data.append(os.path.join(root, file))


if __name__ == '__main__':
    from utils.preprocessing import adjust_black_white_levels

    dataset = RealDatasetMIP(data_root="/home/medcvr/nirmal/data")
    print(len(dataset)) # 16    
    volume, keypoints = dataset[15]
    print(volume.shape) # (224, 224, 3)
    RealDatasetMIP.visualize_mip_views(mip_stack=volume, save_path='mip_combined_resized.png')
    print(volume.shape, keypoints.shape) # (224, 224, 3) (6, 3)

    # volume = adjust_black_white_levels(volume * 255.0, 130, 160) / 255.0
    # visualize_volume(volume, keypoints, adjust_black_white=False)

