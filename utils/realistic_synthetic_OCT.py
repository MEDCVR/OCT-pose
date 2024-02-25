import numpy as np
from utils import visualize_synthetic_OCT

filepath = "./Synthetic_OCT/Side1/set8_2_44.npy"
filepath = "/Volumes/T7/Anton/2023-09-28 - New Gripper/bot_1/set10_2.npy"

# slice_step = 7
# volume = np.load(filepath)[0]
# volume = volume[::slice_step, ::slice_step, ::slice_step]
# print(volume.shape)

visualize_synthetic_OCT.visualize_volume(filepath, real=True)
