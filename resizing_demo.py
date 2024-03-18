import time

import SimpleITK as sitk
import torch
from scipy.ndimage import zoom

from pose_estimation.config import *
from pose_estimation.utils.preprocessing import *


def resize_volume(volume, size, mode='trilinear'):
    """
    Resize a 3D volume tensor.

    Args:
        volume (torch.Tensor): Input 3D volume tensor with shape (depth, height, width).
        size (tuple or list): Desired output size (depth, height, width).
        mode (str): Interpolation mode. Options are 'nearest', 'bilinear', or 'trilinear'.

    Returns:
        torch.Tensor: Resized volume tensor.
    """
    # Reshape the volume to (batch_size, channels, depth, height, width) for interpolation
    volume = volume.unsqueeze(0).unsqueeze(0)  # Add batch and channel dimensions
    # Apply interpolation
    resized_volume = torch.nn.functional.interpolate(volume, size=size, mode=mode)
    # Remove batch and channel dimensions
    resized_volume = resized_volume.squeeze(0).squeeze(0)
    return resized_volume


if __name__ == "__main__":
    VOXEL_DEPTH = 13.481
    VOXEL_HEIGHT = 9.375
    VOXEL_WIDTH = 15.876

    vol_np = np.load(os.path.join(FINAL_BOTTOM1, "set9_3_100.npy"))
    vol_np = np.transpose(vol_np, (1, 0, 2))
    # vol_np = vol_np[::3, ::3, ::3]

    vol_np = adjust_black_white_levels(vol_np, 130, 160)

    old_shape = vol_np.shape
    new_shape = old_shape * np.array([VOXEL_DEPTH, VOXEL_HEIGHT, VOXEL_WIDTH]) / 10

    # resize the volume
    vol_torch = torch.from_numpy(vol_np).float().to(torch.device('cpu'))
    start = time.time()
    # vol_np = zoom(vol_np, new_shape / old_shape, order=1)  # extremely slow, 0.5 seconds even with order 1
    vol_torch = resize_volume(vol_torch, tuple(new_shape.astype(int)), mode='nearest')  # still not fast enough, 20 ms
    end = time.time()
    vol_np = vol_torch.detach().cpu().numpy()
    print(f"{old_shape} -> {new_shape} | {(end - start) * 1000} ms")

    # Visualize the volume
    vol_np = np.transpose(vol_np, (1, 0, 2))
    vol = sitk.GetImageFromArray(vol_np)

    # Convert the image to grayscale if necessary
    if vol.GetNumberOfComponentsPerPixel() > 1:
        vol = sitk.VectorIndexSelectionCast(vol, 0, sitk.sitkUInt8)

    print(vol.GetPixelIDTypeAsString())  # 8-bit unsigned integer expected
    sitk.Show(vol)
