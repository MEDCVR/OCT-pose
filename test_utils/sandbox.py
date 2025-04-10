import os
import numpy as np
import torch
import utils.sparse_util as sp_util
from models.sparse_models.voxelnextOCT import VoxelNeXtOCT
from model_configs import VoxelNeXtOCTConfig
import torch.backends.cudnn as cudnn
import time 


data_root = '/workspaces/pose/Data/pose-estimation/data'
model_weigth_path = '/workspaces/pose/checkpoints/VoxelNeXtOCT/04-03-2025_05-10-36/VoxelNeXtOCT_140.pth'
data = []

device = torch.device('cuda')
torch.backends.cudnn.enabled = True
cudnn.benchmark = True


for root, dirs, files in os.walk(data_root):
    for file in files:
        if file.endswith('.npy'):
            data.append(os.path.join(root, file))

model = VoxelNeXtOCT(input_channels=1, num_keypoints=6, model_config=VoxelNeXtOCTConfig, regress_rot=True)
checkpoint = torch.load(model_weigth_path)
model.load_state_dict(checkpoint['model_state_dict'])
model.train(False)
model.to(device)

skip_first = True
num_samples = len(data)
time_total = 0
inf_time_total = 0
avg_num_indices = 0

avg_brightness = 0
downsample_factor = [0, 9, 9]
for i in range(num_samples):

    with torch.no_grad():
        vol_path = data[i]

        volume = np.load(vol_path, allow_pickle=True)

        time_start = time.time()
        if len(volume.shape) > 3:
            volume = volume.squeeze()

        volume = volume[:, ::downsample_factor[1], ::downsample_factor[2]]
        #volume = np.transpose(volume, (2, 0, 1))  # height, depth, width -> width, height, depth
        # volume = np.transpose(volume[0], (0, 2, 1))  # for full-size volumes
        volume = np.transpose(volume, (0, 2, 1))
        volume = np.flip(volume, axis=1)
        volume = torch.tensor(volume.copy(), dtype=torch.float32).to(device)
        # Normalize intensities
        volume = volume / 255

        avg_brightness += volume.mean()
        vol_shape_ds = torch.tensor(volume.shape)
        ratio_big = vol_shape_ds * torch.tensor([15.876, 9.375, 13.381]) 
        vol_shape_desired = ratio_big / (ratio_big[2] / vol_shape_ds[2])
        vol_shape_desired[0] = (1096 / downsample_factor[1]) * 15.876 / (ratio_big[2] / vol_shape_ds[2])
        

        ratio_vol = np.divide(vol_shape_desired, vol_shape_ds)
        sp = sp_util.voxel_to_spconv(volume, device=device, batch_size=1, 
                                    sparse_shape=vol_shape_desired.to(device), 
                                    threshold=0.55, 
                                    coord_scale=ratio_vol.to(device))
        inf_time_start = time.time()
        keypoints = model(sp, vol_shape_ds.cuda().unsqueeze(0))

        print(keypoints.mean())
        time_end = time.time()
        inf_time_end = time.time()

        if skip_first and i ==0:
            continue

        if i > 100:
            break

        avg_num_indices += sp.indices.shape[0]

        time_total += (time_end - time_start)
        inf_time_total += (inf_time_end - inf_time_start)

if skip_first:
    num_samples = 100 # num_samples - 1

print('Average brightness:', avg_brightness / num_samples)
print('Volume shape:', volume.shape)
print('AVERAGE EXECUTION TIME:', time_total/num_samples, 'seconds')
print('AVERAGE INF TIME:', inf_time_total/num_samples, 'seconds')
print('Average number of indices:', avg_num_indices/num_samples)
