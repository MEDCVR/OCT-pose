import os
import platform
from dataclasses import dataclass, asdict
from functools import partial

import numpy as np
import torch
import torch.backends.cudnn as cudnn
import wandb
from torch.utils.data import DataLoader
from tqdm import tqdm

from datasets.ismr_dataset import ISMRSampleType
from datasets.ismr_keypoints_dataset import ISMRKeypointsDataset
from train import transform_keypoints, transform_regression
from utils.visualize_synthetic_OCT import visualize_volume
from v2v_pose_net.lib.metrics import MetricsCalcKeypoints, MetricsCalcRegression
from v2v_pose_net.src.v2v_model import V2VModel
from v2v_pose_net.src.v2v_util import extract_coord_from_output
import time


#######################################################################################
# Configurations
@dataclass
class Config:
    # data_root = "/gpfs/space/home/zaliznyi/data/Synthetic OCT"
    data_root = "C:/Data/OCT/Synthetic OCT"

    keypoints = True

    device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')
    dtype = torch.float

    checkpoint_path = 'checkpoint/keypoints/epoch85.pth'

    batch_size = 1

    loader_num_workers = 6 if platform.system() != 'Windows' else 0

    output_channels = 6 if keypoints else 8

    pool_factor = 2

    input_size = 88
    output_size = input_size // pool_factor


if __name__ == '__main__':
    config = Config()

    run = wandb.init(
        project="Pose Estimation using OCT ICRA 2025",
        name=f"{'[Test] Keypoints Synthetic' if config.keypoints else '[Test] Regression Synthetic'}",
        config=asdict(config),
        tags=["test", "synthetic-dataset", "V2V Pose Net"],
        mode="disabled",
    )

    if config.device == torch.device('cuda'):
        torch.backends.cudnn.enabled = True
        cudnn.benchmark = True
    print('cudnn.enabled: ', torch.backends.cudnn.enabled)
    print('cudnn.benchmark: ', cudnn.benchmark)

    #######################################################################################
    # Data, transform, dataset and loader
    # Dataset and loader
    print(f'==> Preparing dataloaders with {config.loader_num_workers} workers ..')

    transform_kps_partial = partial(transform_keypoints, pool_factor=config.pool_factor, output_size=config.output_size)
    test_set = ISMRKeypointsDataset(root_dir=config.data_root, size=config.input_size,
                                    transform=transform_kps_partial if config.keypoints else transform_regression)
    test_loader = DataLoader(test_set, batch_size=config.batch_size,
                             shuffle=False, num_workers=config.loader_num_workers)

    #######################################################################################
    # Model
    print('==> Constructing model ..')
    net = V2VModel(input_channels=1, output_channels=config.output_channels,
                   keypoints=config.keypoints, volume_size=config.input_size)
    net = net.to(config.device, config.dtype)
    net.eval()

    # Checkpoint
    print('==> Loading checkpoint ..')
    checkpoint = torch.load(os.path.join(config.checkpoint_path))
    net.load_state_dict(checkpoint['model_state_dict'])

    #######################################################################################
    # Testing
    metrics_calc = MetricsCalcKeypoints(run, config.pool_factor) if config.keypoints else MetricsCalcRegression()
    time_accum = 0

    with torch.no_grad():
        for batch_idx, (inputs, targets, extra) in tqdm(
                enumerate(test_loader), total=len(test_loader), desc="Batches", leave=False):
            inputs = inputs.to(config.device, config.dtype)

            time_start = time.time()
            outputs = net(inputs)
            time_accum += time.time() - time_start

            metrics_calc(outputs, targets, extra)
        metrics_calc.log_epoch()
        run.log({"Execution Time Average": time_accum / len(test_loader)})

    #######################################################################################
    # Inference and Visualization

    # Prepare data
    filepath = "set9_2_52.npy"
    sample_type = ISMRSampleType.Side1
    # inputs, targets, extra = test_set.prepare_item(*transform_ismr_angles(filepath, sample_type))
    inputs, targets, extra = test_set.prepare_item(*test_set.get_item_by_name(sample_type, filepath))

    # Inference
    with torch.no_grad():
        inputs = inputs.unsqueeze(0)  # Add batch dimension
        inputs = inputs.to(config.device, config.dtype)
        outputs = net(inputs)

    # Visualization
    volume = inputs.squeeze().detach().cpu().numpy()

    keypoints_gt = extra["keypoints"]

    outputs = outputs.detach().cpu().numpy()
    keypoints_pred = extract_coord_from_output(outputs, config.pool_factor)
    keypoints_pred = keypoints_pred[0]  # remove batch dimension

    position, orientation, theta1, theta2 = ISMRKeypointsDataset.calc_targets(keypoints_pred)
    target_position, target_orientation, target_theta1, target_theta2 = \
        extra["position"], extra["orientation"], extra["theta1"], extra["theta2"]

    position_avg_dist_error = np.mean(np.linalg.norm(position - target_position, axis=0))
    orientation_avg_error = np.mean(np.linalg.norm(orientation - target_orientation, axis=0))
    theta1_avg_error = np.mean(np.abs(theta1 - target_theta1))
    theta2_avg_error = np.mean(np.abs(theta2 - target_theta2))

    text = f"""Errors for {sample_type.name} - {filepath}
Pos: {position_avg_dist_error}
Ornt: {orientation_avg_error}
T1: {theta1_avg_error}
T2: {theta2_avg_error}
"""

    visualize_volume(volume, fake=True, loss_depthwise=False,
                     keypoints=[(keypoints_gt, (0, 1, 0)), (keypoints_pred, (1, 0, 0))], text=text)
