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

""" def voxel_to_spconv(volume, device, sparse_shape, batch_size, threshold=0.5, coord_scale=None):

    volume -= torch.ones(volume.shape).to(device)*threshold # Use threshold as way to get rid of low voxel intensities
    volume = nn.ReLU().to(device)(volume)
    # Get the indices of occupied voxels (non-zero entries)
    occupied_indices = torch.argwhere(volume)  # Shape: (N, 3), where N is the number of occupied voxels
    # Concatenate batch indices and occupied voxel coordinates

    # Create features tensor (e.g., ones)
    occupied_indices = occupied_indices.long()
    # Extract the voxel intensities using advanced indexing
    voxel_intensities = volume[occupied_indices[:, 0], occupied_indices[:, 1], occupied_indices[:, 2]] 
    # Add the voxel intensities back to get their original values, and expand dim 
    features = voxel_intensities.unsqueeze(dim=1) + torch.ones((voxel_intensities.shape[0], 1)).to(device) * threshold

    if coord_scale is not None:
        occupied_indices = occupied_indices * coord_scale[None, :]
        occupied_indices = torch.round(occupied_indices, decimals=0)
        occupied_indices.to(torch.int64)
        sparse_shape = torch.round(sparse_shape, decimals=0)
        
    batch_indices = torch.zeros((occupied_indices.size(0), 1), dtype=torch.int32).to(device)  # Shape: (N, 1)\
    coordinates = torch.cat([batch_indices, occupied_indices.type(torch.int32)], dim=1)  # Shape: (N, 4)
    
    
    return spconv.SparseConvTensor(
            features=features,
            indices=coordinates.int(),
            spatial_shape=sparse_shape.int(),
            batch_size=batch_size
        ) """


if __name__ == '__main__':
    print('Hi')
    data_dir = "/workspaces/pose/Data/MiniTest"
    samples = sorted(glob.glob(os.path.join(data_dir, "*.npy")))
    model_weigth_path = '/workspaces/pose/checkpoints/VoxelNeXtOCT/04-03-2025_05-10-36/VoxelNeXtOCT_140.pth'
    print(len(samples))
    data = []
    num_samples = 2

    device = torch.device('cuda')

    
    model = VoxelNeXtOCT(input_channels=1, num_keypoints=6, model_config=VoxelNeXtOCTConfig, regress_rot=True)
    #optimizer = torch.optim.Adam(model.parameters(), lr=0.067)
    checkpoint = torch.load(model_weigth_path)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    model.to(device)

    
    #optimizer.load_state_dict(checkpoint['optimizer_state_dict'])

    """ torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True)

    seed = 0
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed) """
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
        
        model.eval()
        with torch.no_grad():
            keypoints = model(sp, torch.tensor(vol_shape_desired, dtype=torch.float32).to(device))
        
        print('Sample name:', vol_path.replace(data_dir, ''))
        keypoints = keypoints.detach().cpu().numpy()
        print('keyponits vox:', keypoints)
        keypoints = keypoints.squeeze()
        keypoints = keypoints.reshape(-1, 3)
        keypoints = keypoints * vox2mm_ratio[None, :]
        print('keypoints:', keypoints)
        pos, theta1, theta2 = calc_pos_and_joint_angles(keypoints)
        print('Theta1:', theta1)
        print('Theta2:', theta2)



'''
            vol_shape_ds = torch.tensor(volume.shape, dtype=torch.float32)
            ratio_big = vol_shape_ds * torch.tensor([15.876, 9.375, 13.381]) 
            vol_shape_desired = ratio_big / (ratio_big[2] / vol_shape_ds[2])
            vol_shape_desired[0] = (1096 / 7) * 15.876 / (ratio_big[2] / vol_shape_ds[2])

            ratio_vol = torch.divide(vol_shape_desired, vol_shape_ds)
            # sp = voxel_to_spconv(volume, device=device, batch_size=1, 
            #                             sparse_shape=vol_shape_desired.to(device), 
            #                             threshold=0.5, 
            #                             coord_scale=ratio_vol.to(device))

'''