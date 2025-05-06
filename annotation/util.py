import numpy as np

from utils.preprocessing import rescale_oct_to_norm, adjust_black_white_levels

def load_npy(data_path, downsample=False, is_28_slices=False, bw_levels=(130, 160)):
    vol_np = np.load(data_path)
    # Note: sometimes scans come out with an extra dimension. Squeeze if that's the case. //Erik
    
    if len(vol_np.shape) > 3:
        vol_np = vol_np.squeeze()
    vol_shape = vol_np.shape
    if not(vol_shape[2] > vol_shape[1]) and not(vol_shape[2] < vol_shape[0]):
        vol_np = np.transpose(vol_np, (0, 2, 1))
    else:
        vol_np = np.transpose(vol_np, (2, 0, 1))  # height, depth, width -> width, height, depth

    if downsample:
        if vol_np.shape[0] == 28:
            vol_np = vol_np[:, ::7, ::7]
        else:
            vol_np = vol_np[::7, ::7, ::7]
    vol_np = np.flip(vol_np, axis=1)

    vol_np = vol_np / 255.0
    vol_np = rescale_oct_to_norm(vol_np, target_depth_resolution=300, is_28_slices=is_28_slices)
    vol_np = (vol_np * 255.0).astype(np.uint8)

    vol_np = adjust_black_white_levels(vol_np, bw_levels[0], bw_levels[1])

    #vol_np[:, -10:, :] = 0  # Remove the noise at the top of volume
    # vol_np[:, :60, :] = 0  # Remove the noise at the bot of volume

    return vol_np
