import os
import numpy as np
import torch
import utils.sparse_util as sp_util
from models.sparse_models.voxelnextOCT import VoxelNeXtOCT
from model_configs import VoxelNeXtOCTConfig
#import torch.backends.cudnn as cudnn
import time 
import glob
from math import degrees
import spconv.pytorch as spconv
import torch.nn as nn
import random
from utils.sparse_util import voxel_to_spconv
from lib.collate_funcs import spconv_collate_fn
from torch.utils.data import DataLoader
from datasets.real_dataset import RealDataset
from lib.data_transforms_sparse import transform_voxelnext_spconv
from functools import partial
from config import main_cfg as config
import json
import numpy as np

try:
    from torch.amp import GradScaler  # Newer versions (2.1+)
except ImportError:
    from torch.cuda.amp import GradScaler  # Older versions (≤2.0)

def compare_layer_weights(json_path1, json_path2):
    """
    Compare weights for each layer in two JSON files (each containing
    an OrderedDict of model-layer => tensor-data pairs).

    The function:
      1. Loads both JSON files.
      2. Compares corresponding layers' data for exact equality.
      3. Returns a list of layer names that differ.

    If there are no differences, returns an empty list.
    """
    # Load saved dictionaries from JSON
    with open(json_path1, 'r') as f1:
        data1 = json.load(f1)
    with open(json_path2, 'r') as f2:
        data2 = json.load(f2)

    # Quick check: compare the sets of keys
    keys1, keys2 = set(data1.keys()), set(data2.keys())
    if keys1 != keys2:
        missing_in_1 = keys2 - keys1
        missing_in_2 = keys1 - keys2
        raise ValueError(
            f"Layer mismatch between files. "
            f"Missing in {json_path1}: {missing_in_1}. Missing in {json_path2}: {missing_in_2}."
        )

    # Compare layer weights
    diff_layers = []
    for layer_name in data1.keys():
        arr1 = np.array(data1[layer_name], dtype=np.float32)
        arr2 = np.array(data2[layer_name], dtype=np.float32)

        # Compare shapes first
        if arr1.shape != arr2.shape:
            diff_layers.append(layer_name)
            continue

        # Compare element-wise exact equality
        if not np.array_equal(arr1, arr2):
            diff_layers.append(layer_name)

    return diff_layers

def angle_between_direction_vecs(vec1, vec2):

    cosine_sim = np.dot(vec1, vec2)/(np.linalg.norm(vec1)*np.linalg.norm(vec2))
    cosine_sim = np.clip(cosine_sim, -1, 1)
    return degrees(np.arccos(cosine_sim))

def calc_pos_and_joint_angles(keypoints):
    # Calculate estimated position and joint angles
    
    # Calc average keypoint distance
    position = keypoints[2, :]

    # Calc joint angle errors
    theta1_est = angle_between_direction_vecs(keypoints[1, :] - keypoints[0, :], keypoints[3, :] - keypoints[2, :])

    if abs(theta1_est) > 90:
        theta1_est = 180 - theta1_est

    theta2_est = angle_between_direction_vecs(keypoints[3, :] - keypoints[2, :], keypoints[5, :] - keypoints[4, :])

    return position, theta1_est, theta2_est



if __name__ == '__main__':
    print('Hi')
    data_dir = "/workspaces/pose/Data/MiniTest"
    samples = sorted(glob.glob(os.path.join(data_dir, "*.npy")))
    
    model_weigth_path = '/workspaces/pose/checkpoints/VoxelNeXtOCT/04-03-2025_05-10-36/VoxelNeXtOCT_140.pth'
    #print(len(samples))
    data = []
    num_samples = 2
    grad_scaler = GradScaler()

    device = torch.device('cuda')
    
    model = VoxelNeXtOCT(input_channels=1, num_keypoints=6, model_config=VoxelNeXtOCTConfig, regress_rot=True)
    #optimizer = torch.optim.Adam(model.parameters(), lr=0.067)
    checkpoint = torch.load(model_weigth_path)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    model.cuda()

    
    #optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    '''
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True)

    seed = 0
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed) '''
    torch.manual_seed(0)
    skip_first = False
    num_samples = 2
    time_total = 0
    inf_time_total = 0
    avg_num_indices = 0
    
    downsample_factor = [0, 7, 7]
    np.set_printoptions(suppress=True)

    
    for i in range(num_samples):

        vol_path = samples[i]

        volume = np.load(vol_path, allow_pickle=True) / 255

        time_start = time.time()
        if len(volume.shape) > 3:
            volume = volume.squeeze()

        

        #volume = np.transpose(volume, (2, 0, 1))  # height, depth, width -> width, height, depth
        # volume = np.transpose(volume[0], (0, 2, 1))  # for full-size volumes
        volume = np.transpose(volume, (0, 2, 1))
        volume = np.flip(volume, axis=1)
        #volume = torch.tensor(volume.copy(), dtype=torch.float32).to(device)
        # Normalize intensities
        
        volume = volume[:, ::downsample_factor[1], ::downsample_factor[2]]

        vol_shape_ds = np.array(volume.shape)
        ratio_big = vol_shape_ds * np.array([15.876, 9.375, 13.381]) 
        vol_shape_desired = ratio_big / (ratio_big[2] / vol_shape_ds[2])
        vol_shape_desired[0] = (1096 / downsample_factor[1]) * 15.876 / (ratio_big[2] / vol_shape_ds[2])
        
        volume = torch.tensor(volume.copy(), dtype=torch.float32).to(device)
        
        ratio_vol = np.divide(vol_shape_desired, vol_shape_ds)
        

        sp = voxel_to_spconv(volume, device=device, batch_size=1, 
                                sparse_shape=torch.tensor(vol_shape_desired).to(device), 
                                threshold=0.5, 
                                coord_scale=torch.tensor(ratio_vol).to(device))

        
        vox2mm_ratio = np.divide(np.array([17.42624, 10.8288, 26.136]), vol_shape_desired)
        inf_time_start = time.time()
        
        vol_shape = torch.tensor(vol_shape_desired, dtype=torch.float32).to(device).unsqueeze(0)
        model.eval()
        with torch.no_grad():
            keypoints = model(sp, vol_shape)
        
        #print('Sample name:', vol_path.replace(data_dir, ''))
        keypoints = keypoints.detach().cpu().numpy()
        print('keyponits vox:', keypoints)
        keypoints = keypoints.squeeze()
        keypoints = keypoints.reshape(-1, 3)
        keypoints = keypoints * vox2mm_ratio[None, :]
        print('keypoints:', keypoints)
        pos, theta1, theta2 = calc_pos_and_joint_angles(keypoints)
        print('Theta1:', theta1)
        print('Theta2:', theta2)

        if i == 1:
            break
