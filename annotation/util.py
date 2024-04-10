import numpy as np

from utils.preprocessing import rescale_oct_to_norm, adjust_black_white_levels


def load_npy(data_path):
    vol_np = np.load(data_path)

    vol_np = np.transpose(vol_np, (2, 0, 1))  # height, depth, width -> width, height, depth
    vol_np = np.flip(vol_np, axis=1)

    vol_np = vol_np / 255.0
    vol_np = rescale_oct_to_norm(vol_np, target_depth_resolution=300)
    vol_np = (vol_np * 255.0).astype(np.uint8)

    vol_np = adjust_black_white_levels(vol_np, 130, 160)

    vol_np[:, -10:, :] = 0  # Remove the noise at the top of volume
    # vol_np[:, :60, :] = 0  # Remove the noise at the bot of volume

    return vol_np
