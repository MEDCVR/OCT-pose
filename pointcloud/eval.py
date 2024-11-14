import torch
import numpy as np
import json
import pcloud_util as pc_util
from utils.vis_util import visualize_volume
import config
from config import BaseConfig
from dataclasses import dataclass, asdict
import new_models.MedicalNetModified as MedNetMod
import os
import lib.data_transforms as trans
from functools import partial
from new_models.loss_funcs import WeightedMSELoss
import new_models.mednextv1.create_mednext_v1 as mednext


def test_and_plot_single_sample(vol_path, label_path, model, transform):
    """ Check heatmap generateion for a single sample and plot the results. 
        Good for some initial sanity checking of trained models, or looking 
        into how they perform on specific volumes. 
    """
    volume = np.load(vol_path, allow_pickle=True) / 255.0
    if len(volume.shape) > 3:
        volume = volume.squeeze()
    volume = np.transpose(volume, (0, 2, 1))
    volume = np.flip(volume, axis=1)

    with open(label_path, "r") as f:
        data_json = json.load(f)
        keypoints = np.array(data_json["keypoints"])
        keypoints = keypoints / data_json["volume_size"] * volume.shape

    vol_dict = transform(volume, keypoints, vol_path)

    in_vol = vol_dict['input']
    in_vol = in_vol.unsqueeze(dim=0)
    heatmaps_est = model(in_vol)
    #heatmaps_est = heatmaps_est.squeeze()
    #loss = torch.nn.MSELoss()
    loss = WeightedMSELoss(weight=torch.tensor([1, 10]))
    print('Loss:', loss(heatmaps_est, vol_dict['target']))
    heatmaps_est = heatmaps_est.detach().cpu()
    heatmaps_est = heatmaps_est.squeeze()
    keypoints_est = pc_util.heatmaps_to_keypoints(heatmaps_est, 6, sigma=3) #pc_util.soft_argmax(heatmaps_est)
    keypoints_gt = vol_dict['keypoints']

    np.set_printoptions(suppress=True)
    keypoints_est = keypoints_est.squeeze()
    print('Estimated keypoints:')
    print(keypoints_est)
    print('Ground Truth keypoints:')
    print(keypoints_gt)
    
    print('Keypoint distance error:')
    for i in range(keypoints_est.shape[0]):
        print(np.linalg.norm(keypoints_est[i, :] - keypoints_gt[i, :]))

    visualize_volume(in_vol.detach().cpu().numpy().squeeze(), heatmaps=heatmaps_est.squeeze().numpy())

    

def eval_on_test_data(set, model):
    """ Evaluate a model on an entire test dataset, printing
        all relevant metrics. 
    """
    for i in range(len(set)):
        current_set = set[i]
        vol, keypoints_mm, trans_dict = current_set['volume'], current_set['keypoints_mm'], current_set['trans_dict']

        
    
    return

# Configurations
@dataclass(frozen=True)
class Config(BaseConfig):
    pass


if __name__ == '__main__':
    config = Config()
    vol_path = 'C:\\Users\\Micro Lab ML\\Desktop\\Erik\\OCT Project\\ML Data for RaL paper\\pose-estimation\\data\\July 2\\other_object+mirror\\12_preview.npy'
    label_path = 'C:\\Users\\Micro Lab ML\\Desktop\\Erik\\OCT Project\\ML Data for RaL paper\\pose-estimation\\labels_all\\July 2\\other_object+mirror\\12.json'
    model_path = 'C:\\Users\\Micro Lab ML\\Desktop\\Erik\\OCT Project\\pose\\pointcloud\\saved_models\\MedNeXt\\MedNeXt - 11Nov24_320.pth'

    torch.manual_seed(0)
    model = mednext.create_mednext_v1(num_input_channels=1, num_classes=6, model_id='S')
    saved_model = torch.load(model_path)
    model.load_state_dict(saved_model['model_state_dict'])
    model.to(config.device)
    model.eval()

    transform = partial(trans.transform_MedNeXt, config=config, augmentations=None, cube=True)
    test_and_plot_single_sample(vol_path, label_path, model, transform)