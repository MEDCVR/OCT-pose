import os
import time
from dataclasses import dataclass, asdict
from functools import partial

import numpy as np
import torch
import wandb
from torch.utils.data import DataLoader
from tqdm import tqdm

from config import BaseConfig
from datasets.stl_keypoints_dataset_v2 import STLKeypointsDataset
from keypoints.keypoint_calculations import calc_targets_np
from train import transform_keypoints, uniform_split, transform_regression
from utils.vis_util import visualize_volume
from v2v_pose_net.lib.metrics import MetricsCalcKeypoints, MetricsCalcRegression
from v2v_pose_net.src.coordinate_adjuster import CoordinateAdjuster
from v2v_pose_net.src.v2v_model import V2VModel
from v2v_pose_net.src.v2v_util import extract_coord_from_output


#######################################################################################
# Configurations
@dataclass(frozen=True)
class Config(BaseConfig):
    data_root: str = "C:/Data/OCT/STLs V2"

    keypoints: bool = True

    checkpoint_path: str = f"checkpoint/{'keypoints' if keypoints else 'regression'}/epoch4.pth"

    batch_size: int = 1

    output_channels: int = 6 if keypoints else 8

    mixed_loss: bool = False

    cache_dir: str = None
    random_flip: bool = False
    remove_bright_voxels: bool = False
    signal_loss_depthwise: bool = False
    gaussian_noise: bool = False
    speckle_noise: bool = False
    rescale_to_oct: bool = False

    slices28: bool = False  # Real-time OCT scanner will produce 28x1152x1936 volumes


if __name__ == '__main__':
    config = Config()

    run = wandb.init(
        project="Pose Estimation using OCT ICRA 2025",
        name=f"{'[Test] Keypoints Synthetic' if config.keypoints else '[Test] Regression Synthetic'}",
        config=asdict(config),
        tags=["test", "synthetic-dataset", "V2V Pose Net"],
        mode="disabled",
    )

    #######################################################################################
    # Data, transform, dataset and loader
    # Dataset and loader
    print(f'==> Preparing dataloaders with {config.loader_num_workers} workers ..')

    transform_partial = partial(transform_keypoints if config.keypoints else transform_regression, config=config)
    dataset = STLKeypointsDataset(config.data_root, config.rescale_target_resolution, config.resize_to_cube,
                                  transform=transform_partial)
    _, test_set = uniform_split(dataset, config.val_split, {62, 299, 368, 401, 405, 442, 562, 618})
    test_loader = DataLoader(test_set, batch_size=config.batch_size,
                             shuffle=False, num_workers=config.loader_num_workers)

    #######################################################################################
    # Model
    coordinate_adjuster = CoordinateAdjuster(dataset.get_input_size(), config.coordinate_adjuster_scale_factor)

    print('==> Constructing model ..')
    net = V2VModel(input_channels=1, output_channels=config.output_channels, keypoints=config.keypoints)
    net = net.to(config.device, config.dtype)
    net.eval()

    # Checkpoint
    # print('==> Loading checkpoint ..')
    # checkpoint = torch.load(os.path.join(config.checkpoint_path))
    # net.load_state_dict(checkpoint['model_state_dict'])

    #######################################################################################
    # Testing
    metrics_calc = MetricsCalcKeypoints(run, coordinate_adjuster, config.mixed_loss, subset="test") \
        if config.keypoints else MetricsCalcRegression(subset="test")
    time_accum = 0

    with torch.no_grad():
        for batch_idx, (inputs, targets, extra) in tqdm(
                enumerate(test_loader), total=len(test_loader), desc="Batches", leave=False):
            inputs = inputs.to(config.device, config.dtype)

            time_start = time.time()
            outputs = net(inputs)
            time_accum += time.time() - time_start

            metrics_calc(outputs, targets, extra, 0)
        metrics_calc.log_epoch()
        run.log({"Execution Time Average": time_accum / len(test_loader)})
        print(f"Execution Time Average: {time_accum / len(test_loader)}")

    #######################################################################################
    # Inference and Visualization

    # Prepare data
    idx = 0
    inputs, targets, extra = test_set[idx]

    # Inference
    with torch.no_grad():
        inputs = inputs.unsqueeze(0)  # Add batch dimension
        inputs = inputs.to(config.device, config.dtype)
        outputs = net(inputs)

    # Visualization
    volume = inputs.squeeze().detach().cpu().numpy()

    keypoints_gt = extra["keypoints"]

    outputs = outputs.detach().cpu().numpy()
    keypoints_pred = extract_coord_from_output(outputs, coordinate_adjuster)
    keypoints_pred = keypoints_pred[0]  # remove batch dimension

    position, orientation, theta1, theta2 = calc_targets_np(keypoints_pred)
    target_position, target_orientation, target_theta1, target_theta2 = \
        extra["position"], extra["orientation"], extra["theta1"], extra["theta2"]

    position_avg_dist_error = np.mean(np.linalg.norm(position - target_position, axis=0))
    orientation_avg_error = np.mean(np.linalg.norm(orientation - target_orientation, axis=0))
    theta1_avg_error = np.mean(np.abs(theta1 - target_theta1))
    theta2_avg_error = np.mean(np.abs(theta2 - target_theta2))

    text = f"""Errors for Sample {idx}
Pos: {position_avg_dist_error}
Ornt: {orientation_avg_error}
T1: {theta1_avg_error}
T2: {theta2_avg_error}
"""

    visualize_volume(volume, keypoints=[(keypoints_gt, (0, 1, 0)), (keypoints_pred, (1, 0, 0))], text=text)
