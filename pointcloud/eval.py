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
    keypoints_est = pc_util.soft_argmax(heatmaps_est)
    keypoints_gt = vol_dict['keypoints']

    print('Estimated keypoints:')
    print(keypoints_est)
    print('Ground Truth keypoints:')
    print(keypoints_gt)

    #heatmaps_est -= torch.ones(heatmaps_est.shape)*heatmaps_est.min()
    #heatmaps_est = torch.divide(heatmaps_est, heatmaps_est.max())
    

    visualize_volume(in_vol.detach().cpu().numpy().squeeze(), heatmaps=heatmaps_est.squeeze().numpy()[1:, :, :, :])

    

def eval_on_test_data(data_root, label_root, model):
    """ Evaluate a model on an entire test dataset, printing
        all relevant metrics. 
    """

# Configurations
@dataclass(frozen=True)
class Config(BaseConfig):
    pass


if __name__ == '__main__':
    config = Config()
    vol_path = 'F:\\pose-estimation\\data\\July 17\\other_object\\3_preview.npy'
    label_path = 'F:\\pose-estimation\\labels_all\\July 17\\other_object\\3.json'
    model_name = 'Medical Net Mod Cubic Pretrained - 3Nov24_60.pth'

    model = MedNetMod.resnet200(shortcut_type='B', sample_input_D=56, sample_input_H=56, sample_input_W=56, num_seg_classes=6).to(config.device)
    saved_model = torch.load(os.path.join(config.checkpoint_dir, model_name))
    model.load_state_dict(saved_model['model_state_dict'])
    model.to(config.device)
    model.eval()

    transform = partial(trans.transform_MedNet_modified, config=config, augmentations=None, cube=True)
    test_and_plot_single_sample(vol_path, label_path, model, transform)