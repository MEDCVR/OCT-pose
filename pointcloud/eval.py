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


def test_and_plot_single_sample(vol_path, label_path, model, transform, show_outputs=True):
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
    
    heatmaps_est = heatmaps_est.detach().cpu()
    heatmaps_est = heatmaps_est.squeeze()
    keypoints_est = pc_util.heatmaps_to_keypoints(heatmaps_est, 6, sigma=3) #pc_util.soft_argmax(heatmaps_est)
    keypoints_gt = vol_dict['metrics_dict']['keypoints']

    np.set_printoptions(suppress=True)
    keypoints_est = keypoints_est.squeeze()
    
    num_kps = keypoints_est.shape[0]
    distances = np.zeros(num_kps)
    for i in range(num_kps):
        distances[i] = np.linalg.norm(keypoints_est[i, :] - keypoints_gt[i, :])

    if show_outputs:
        print('Estimated keypoints:')
        print(keypoints_est)
        print('Ground Truth keypoints:')
        print(keypoints_gt)
        print('Keypoint distance error:')
        print(distances)
        visualize_volume(in_vol.detach().cpu().numpy().squeeze(), heatmaps=heatmaps_est.squeeze().numpy())

    return distances

    

def eval_on_test_data(set, model, transform):
    """ Evaluate a model on an entire test dataset, printing
        all relevant metrics. 
    """
    for i in range(len(set)):
        current_set = set[i]
        vol, keypoints_mm, trans_dict = current_set['volume'], current_set['keypoints_mm'], current_set['trans_dict']
        
    
    return


def loop_through_val_txt(val_txt_path, root_path, model, transform):
    
    val_paths = []
    val_root = 'C:\\Users\\Micro Lab ML\\Desktop\\Erik\\OCT Project\\ML Data for RaL paper\\pose-estimation\\data'
    with open(val_txt_path) as val_file:
        for path in val_file:
            path = os.path.normpath(path)
            path = path.replace(val_root, root_path)
            path = path.replace("\n", "")
            val_paths.append(path)

    good_vols = []
    bad_vols = []
    for path in val_paths:
        label_path = path.replace("data", "labels_all")
        label_path = label_path.replace("_artprev", "")
        label_path = label_path.replace("_preview", "")
        label_path = label_path.replace(".npy", ".json")

        if not path == "":
            distances = test_and_plot_single_sample(path, label_path, model, transform, show_outputs=False)
            if np.max(distances) > 7:
                bad_vols.append(path)
            else:
                good_vols.append(path)

    print('Good volumes (all keypoints are below 7 vox error):')
    for path in good_vols: print(path)
    print('Bad volumes:')
    for path in bad_vols: print(path)

    return


# Configurations
@dataclass(frozen=True)
class Config(BaseConfig):
    pass


if __name__ == '__main__':
    config = Config()
    vol_path = 'C:\\Users\\Micro Lab ML\\Desktop\\Erik\\OCT Project\\ML Data for RaL paper\\pose-estimation\\data\\May 22\\other_objects\\6_artprev.npy'
    label_path = 'C:\\Users\\Micro Lab ML\\Desktop\\Erik\\OCT Project\\ML Data for RaL paper\\pose-estimation\\labels_all\\May 22\\other_objects\\6.json'
    model_path = 'C:\\Users\\Micro Lab ML\\Desktop\\Erik\\OCT Project\\pose\\pointcloud\\saved_models\\MedNeXt\\MedNeXt - 11Nov24_320.pth'

    torch.manual_seed(0)
    model = mednext.create_mednext_v1(num_input_channels=1, num_classes=6, model_id='S')
    saved_model = torch.load(model_path)
    model.load_state_dict(saved_model['model_state_dict'])
    model.to(config.device)
    model.eval()

    transform = partial(trans.transform_MedNeXt, config=config, augmentations=None)
    test_and_plot_single_sample(vol_path, label_path, model, transform)
    
    #val_text_path = 'D:\\UofT\\code libs\\pose\\pointcloud\\validation_set.txt'
    #data_root = 'E:\\pose-estimation\\data'
    #loop_through_val_txt(val_text_path, data_root, model, transform)
