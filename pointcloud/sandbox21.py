import numpy as np
import torch
import os
import sys

sys.path.append(os.path.abspath('/workspaces/pose'))
import pointcloud.pcloud_util as pc_util
import json
from pointcloud.new_models.VoxelNeXtMini2 import VoxelNeXtMini2
from pointcloud.new_models.loss_funcs import VoxelNeXtLoss
from config import BaseConfig

def transform_voxelnext_spconv(volume, keypoints, volume_path, config, augmentations=None):
    
    if augmentations is not None:
        for augmentation in augmentations:
            volume, keypoints = augmentation(volume, keypoints)
    
    # If some keypoints are outside of FoV of OCT vol, translate them into vol
    #keypoints = ensure_keypoints_within_OCT_vol(keypoints, volume.shape, stepsize=1)

    # Convert volume shape 
    vol_shape_orig = np.array(volume.shape)
    volume = volume[:, ::4, ::6]
    vol_shape_ds = np.array(volume.shape)
    volume = torch.tensor(volume.copy(), dtype=torch.float32).to(config.device)
    sp = pc_util.voxel_to_spconv(volume, device=config.device, batch_size=config.batch_size, 
                                 sparse_shape=vol_shape_ds, threshold=0.55)
    
    keypoints.reshape((-1, 3))
    keypoints = keypoints * np.divide(vol_shape_ds, vol_shape_orig)[None, :]

    #keypoints_est = pc_util.get_keypoints_from_pcheatmap(coordinates, heatmap, num_keypoints=6, M=50, r=50)
    vox2mm_ratio = np.divide(config.size_mm, vol_shape_ds)
    return {'input': sp,
            'vol_shape': torch.tensor(vol_shape_ds, dtype=torch.int32).to(config.device),
            'target_keypoints' : torch.tensor(keypoints, dtype=torch.float32).to(config.device),
            'metrics_dict': {
                'num_points': sp.indices.shape[0],
                'keypoints_mm' : keypoints * vox2mm_ratio[None, :],
                'vol_path' : volume_path,
                "trans_pad" : np.array([0, 0, 0]),
                "vox2mm_ratio" : vox2mm_ratio,
            }
        }

class Config(BaseConfig):
    pass

'''
config = Config()

vol_path = '/workspaces/pose/Data/pose-estimation/data/July 2/occlusion+ofv/1_preview.npy'
#vol_path = 'C:\\Users\\Micro Lab ML\\Desktop\\Erik\\OCT Project\\pose\\Data\\pose-estimation\\data\\July 2\\mirror\\1_preview.npy'
label_path = '/workspaces/pose/Data/pose-estimation/labels_all/July 2/occlusion+ofv/1.json'
device = torch.device('cuda')

volume = np.load(vol_path) / 255
volume = volume.squeeze()
volume = np.transpose(volume, (0, 2, 1))
volume = np.flip(volume, axis=1)
old_vol_shape = volume.shape


file = open(label_path)
data_json = json.load(file)
keypoints = np.array(data_json["keypoints"])
keypoints = keypoints / data_json["volume_size"] * old_vol_shape

criterion = VoxelNeXtLoss(gamma=10, weights=(1, 1))
criterion2 = torch.nn.L1Loss()
model = VoxelNeXtMini2(input_channels=1, num_keypoints=6, k=10).cuda()
checkpoint = torch.load('/workspaces/pose/pointcloud/saved_models/VoxelNeXtMini/08-01-2025_23-01-57/VoxelNeXtMini_80.pth', weights_only=False)
model.load_state_dict(checkpoint['model_state_dict'])
model.train()

data = transform_voxelnext_spconv(volume, keypoints, '', config, None)
input, target, vol_shape = data['input'], data['target_keypoints'], data['vol_shape']
input_hm, input_reg, target_hm, target_reg = model(input, vol_shape, target) 
loss = criterion(input_hm, input_reg, target_hm, target_reg)

#keypoints = model(input, vol_shape, target) 
#loss = criterion2(keypoints, target)

print(loss)
'''

