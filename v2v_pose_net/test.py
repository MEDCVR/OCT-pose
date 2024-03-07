import os
import platform
from dataclasses import dataclass, asdict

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

    test_set = ISMRKeypointsDataset(root_dir=config.data_root, size=88,
                                    transform=transform_keypoints if config.keypoints else transform_regression)
    test_loader = DataLoader(test_set, batch_size=config.batch_size,
                             shuffle=False, num_workers=config.loader_num_workers)

    #######################################################################################
    # Model
    print('==> Constructing model ..')
    net = V2VModel(input_channels=1, output_channels=config.output_channels,
                   keypoints=config.keypoints, volume_size=88.0)
    net = net.to(config.device, config.dtype)
    net.eval()

    # Checkpoint
    print('==> Loading checkpoint ..')
    checkpoint = torch.load(os.path.join(config.checkpoint_path))
    net.load_state_dict(checkpoint['model_state_dict'])

    #######################################################################################
    # Testing
    metrics_calc = MetricsCalcKeypoints(run) if config.keypoints else MetricsCalcRegression()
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
    # # Inference and Visualization
    #
    # # Prepare data
    # filepath = "set9_2_52.npy"
    # sample_type = ISMRSampleType.Side1
    # # inputs, targets, extra = test_set.prepare_item(*transform_ismr_angles(filepath, sample_type))
    # inputs, targets, extra = test_set.prepare_item(*test_set.get_item_by_name(sample_type, filepath))
    #
    # # Inference
    # inputs = inputs.unsqueeze(0)  # Add batch dimension
    # with torch.no_grad():
    #     inputs = inputs.to(config.device, config.dtype)
    #     outputs = net(inputs)
    #
    # # Visualization
    # volume = inputs.squeeze().detach().cpu().numpy()
    #
    # keypoints_gt = extra["keypoints"]
    #
    # outputs = outputs.detach().cpu().numpy()
    # keypoints_pred = extract_coord_from_output(outputs)
    # keypoints_pred *= 2  # pool factor
    # keypoints_pred = keypoints_pred[0]  # remove batch dimension
    #
    # text = f"""{sample_type.name} - {filepath}
    # """  # TODO add metrics
    #
    # visualize_volume(volume, fake=True, loss_depthwise=False,
    #                  keypoints=keypoints_gt, text=text)
