import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import torch
import utils.sparse_util as sp_util
from models.sparse_models.voxelnextOCT import VoxelNeXtOCT
from config import voxelnext_cfg
from utils.vis_util import visualize_volume
from lib.data_transforms_sparse import transform_voxelnext_spconv
import json 
from utils import util
from annotation.util import load_npy

def preproc_vol(vol_path, label_path, device, downsample_factor=[0, 9, 9]):

    # Load volume
    volume = np.load(vol_path, allow_pickle=True)

    if len(volume.shape) > 3:
        volume = volume.squeeze()

    volume = volume[:, ::downsample_factor[1], ::downsample_factor[2]]
    volume = np.transpose(volume, (0, 2, 1))
    volume = np.flip(volume, axis=1)
    volume = torch.tensor(volume.copy(), dtype=torch.float32).to(device)
    # Normalize intensities
    volume = volume / 255

    vol_shape_ds = torch.tensor(volume.shape)
    ratio_big = vol_shape_ds * torch.tensor([15.876, 9.375, 13.381]) 
    vol_shape_desired = ratio_big / (ratio_big[2] / vol_shape_ds[2])
    vol_shape_desired[0] = (1096 / downsample_factor[1]) * 15.876 / (ratio_big[2] / vol_shape_ds[2])
    

    ratio_vol = np.divide(vol_shape_desired, vol_shape_ds)
    sp, _ = sp_util.voxel_to_spconv(volume, device=device, batch_size=1, 
                                sparse_shape=vol_shape_desired.to(device), 
                                threshold=0.55, 
                                coord_scale=ratio_vol.to(device))
    
    vol_shape_desired_np = vol_shape_desired.detach().cpu().numpy()
    # Load and process keypoints
    with open(label_path, "r") as f:
        labels = json.load(f)
        vol_shape_label = labels['volume_size']
        keypoints = np.array(labels['keypoints'])

        euler_kps, _ = util.get_euler_keypoints2(keypoints, labels)
        
        keypoints = (np.concatenate((keypoints, euler_kps), axis=0) / vol_shape_label) * vol_shape_desired_np
        keypoints[:6, :] = util.ensure_keypoints_within_OCT_vol(keypoints[:6, :], vol_shape_desired_np, stepsize=0.5)
        keypoints[6:, :] = util.ensure_euler_keypoints_within_OCT_vol2(keypoints[2, :], keypoints[6:, :], vol_shape_desired_np, stepsize=1)

    return sp, keypoints, vol_shape_desired.unsqueeze(0)


if __name__ == '__main__':
    
    root_path = 'C:\\Users\\Micro Lab ML\\Desktop\\Erik\\OCT Project\\pose\\Data\\plot-for-paper'
    vol_name = '12.npy'
    fullsize_root = 'F:\\OCT Full size'
    model_weigth_path = 'C:\\Users\\Micro Lab ML\\Desktop\\Erik\\OCT Project\\pose\\checkpoints\\VoxelNeXtOCT_8BatchMotionCluster_153.pth'
    device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')

    model = VoxelNeXtOCT(input_channels=1, num_keypoints=11, model_config=voxelnext_cfg, regress_rot=False)
    checkpoint = torch.load(model_weigth_path)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    model.to(device)

    preview_path = os.path.join(root_path, vol_name).replace('.npy', '_preview.npy')
    fullsize_path = os.path.join(root_path, vol_name)
    label_path = os.path.join(root_path, vol_name).replace('.npy', '.json')

    '''''
    vol_name_preview = vol_name.replace('.npy', '_preview.npy')
    preview_path = root_path # os.path.join(root_path, vol_name_preview)
    fullsize_path = root_path.replace('C:\\Users\\Micro Lab ML\\Desktop\\Erik\\OCT Project\\pose\\Data\\pose-estimation\\data', fullsize_root)
    fullsize_path = fullsize_path.replace('_preview', '').replace('_artprev', '')
    label_path = root_path.replace('data', 'labels_all').replace('_artprev', '').replace('_preview', '').replace('.npy', '.json')
    '''
    sp, keypoints_gt, vol_shape = preproc_vol(preview_path, label_path, device)
    keypoints_est = model(sp, vol_shape.to(device))
    keypoints_est = keypoints_est.cpu().detach().numpy().squeeze()
    #keypoints_gt = keypoints_gt.cpu().detach().numpy()    

    # Load full size volume for visualization
    vol_vis = load_npy(fullsize_path, downsample=False, is_28_slices=False, bw_levels=(140, 255))
    vol_vis_shape = vol_vis.shape
    keypoints_est = keypoints_est * vol_vis_shape / vol_shape.squeeze(0).cpu().numpy()
    keypoints_gt = keypoints_gt * vol_vis_shape / vol_shape.squeeze(0).cpu().numpy()
    visualize_volume(vol_vis, [(keypoints_gt[:, :], (0, 1, 0)), (keypoints_est[:, :], (1, 0, 0))], outline=False)


