import os
from dataclasses import dataclass, asdict
from functools import partial

import torch
import torch.nn as nn
import torch.optim as optim
import wandb
from torch.utils.data import DataLoader
from torch.utils.data import default_collate
from tqdm import tqdm

from config import BaseConfig
from datasets.real_dataset import RealDataset
from datasets.stl_keypoints_dataset_v3 import STLKeypointsDatasetV3
from datasets.util import uniform_split
from lib.data_transforms import transform_keypoints, transform_regression
from lib.metrics import MetricsCalcKeypoints, MetricsCalcRegression, ResultsCollector, write_results_csv
from lib.mixup import Mixup
from lib.solver import train_epoch, val_epoch, test_epoch
from utils.augmentation import RandomFlip, RandomShift, RandomIntensity, RandomContrast, RandomOcclusion
from v2v_pose_net.src.coordinate_adjuster import CoordinateAdjuster
from v2v_pose_net.src.loss import MixedLoss
from v2v_pose_net.src.softargmax import SoftArgMaxHead
from v2v_pose_net.src.v2v_model import V2VModel
from v2v_pose_net.src.v2v_model_double import V2VModelDouble
import pointcloud.new_models.MedicalNetModified as MedNetMod

#######################################################################################
# Configurations
@dataclass(frozen=True)
class Config(BaseConfig):
    pass


if __name__ == '__main__':
    config = Config()
    print(asdict(config))

    run = wandb.init(
        project="pose",
        name=f"{'V2V' if config.keypoints else 'V2V Regression'} {config.date_time}",
        config=asdict(config),
        tags=["V2V Pose Net", "Synthetic", "pretrained" if config.is_model_pretrained else "not pretrained"],
        mode="online" if config.logging_enabled else "disabled",
    )

    #######################################################################################
    # Data, transform, dataset and loader

    # Data
    print('==> Preparing data ..')

    if not os.path.exists(config.checkpoint_dir):
        os.makedirs(config.checkpoint_dir)

    # Dataset and loader
    print(f'==> Preparing dataloaders with {config.loader_num_workers} workers ..')

    if config.is_data_real:
        print(f"==> Creating Real Dataset. Data Root: {config.data_root}")
        dataset = RealDataset(config.data_root)
    else:
        print(f"==> Creating Synthetic Dataset STLs V3. Data Root: {config.data_root}")
        dataset = STLKeypointsDatasetV3(config.data_root)

    train_set, val_set = uniform_split(dataset, config.val_split, {})
    print(f"Train set size: {len(train_set)}, Val set size: {len(val_set)}")
    print(f"Train set indices: {train_set.indices}")
    print(f"Val set indices: {val_set.indices}")

    augmentations = []
    if config.random_flip:
        augmentations.append(RandomFlip())
    if config.random_shift:
        augmentations.append(RandomShift(dataset.get_input_size()))
    if config.random_intensity:
        augmentations.append(RandomIntensity())
    if config.random_contrast:
        augmentations.append(RandomContrast())
    if config.random_occlusion:
        augmentations.append(RandomOcclusion())

    train_set.dataset.transform = partial(transform_keypoints if config.keypoints else transform_regression,
                                          config=config, augmentations=augmentations)
    val_set.dataset.transform = partial(transform_keypoints if config.keypoints else transform_regression,
                                        config=config, augmentations=[])

    if config.mixup:
        mixup = Mixup(config.mixup_alpha)
        collate = lambda batch: mixup(*default_collate(batch))
    else:
        collate = None

    train_loader = DataLoader(train_set, batch_size=config.batch_size,
                              shuffle=True, num_workers=config.loader_num_workers, collate_fn=collate)
    val_loader = DataLoader(val_set, batch_size=config.batch_size,
                            shuffle=False, num_workers=config.loader_num_workers)

    #######################################################################################
    # Model, criterion and optimizer
    print('==> Constructing model ..')

    coordinate_adjuster = CoordinateAdjuster(dataset.get_input_size(), config.coordinate_adjuster_scale_factor)

    #net = V2VModel(input_channels=1, output_channels=config.output_channels, keypoints=config.keypoints)
    net = V2VModelDouble(input_channels=1, output_channels=config.output_channels, keypoints=config.keypoints)
    if config.load_checkpoint is not None:
        checkpoint = torch.load(config.load_checkpoint)
        net.load_state_dict(checkpoint['model_state_dict'])

    if config.mixed_loss:
        net = SoftArgMaxHead(net, config.output_channels, dataset.get_input_size(),
                             coordinate_adjuster, config.softargmax_softmax_temperature_init)
    net = net.to(config.device, config.dtype)

    if config.mixed_loss:
        criterion = MixedLoss(config.one_hot_heatmap, config.heatmap_weight, config.keypoint_weight,
                              config.position_weight, config.orientation_weight,
                              config.theta1_weight, config.theta2_weight)
    else:
        criterion = nn.MSELoss()

    optimizer = optim.Adam(net.parameters(), lr=config.lr, weight_decay=config.weight_decay)
    # scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, factor=0.5, patience=15, cooldown=15, min_lr=1e-6)
    # scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=5, eta_min=0)
    # scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=5, gamma=0.1)

    #######################################################################################
    # Resume
    start_epoch = config.start_epoch
    if config.resume_train:
        # Load checkpoint
        epoch = config.resume_after_epoch
        checkpoint_file = os.path.join(config.checkpoint_dir, f'epoch{epoch}.pth')

        print('==> Resuming from checkpoint after epoch {} ..'.format(epoch))
        assert os.path.isdir(config.checkpoint_dir), 'Error: no checkpoint directory found!'
        assert os.path.isfile(checkpoint_file), 'Error: no checkpoint file of epoch {}'.format(epoch)

        checkpoint = torch.load(os.path.join(config.checkpoint_dir, f'epoch{epoch}.pth'))
        net.load_state_dict(checkpoint['model_state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        start_epoch = checkpoint['epoch'] + 1

    #######################################################################################
    # Train and Validate
    print('==> Training ..')

    metrics_calc_train = MetricsCalcKeypoints(run, coordinate_adjuster, config.mixed_loss, "train") \
        if config.keypoints else MetricsCalcRegression(run, "train")
    metrics_calc_val = MetricsCalcKeypoints(run, coordinate_adjuster, config.mixed_loss, "val") \
        if config.keypoints else MetricsCalcRegression(run, "val")

    for epoch in tqdm(range(start_epoch, config.start_epoch + config.epochs_num), desc="Epochs"):
        train_epoch(net, criterion, optimizer, train_loader, device=config.device, dtype=config.dtype,
                    logger=metrics_calc_train if not config.mixup else None)

        metrics_calc_train.log_epoch()

        val_epoch(net, criterion, val_loader, device=config.device, dtype=config.dtype, logger=metrics_calc_val)
        val_epoch_loss = metrics_calc_val.log_epoch()


        # scheduler.step(val_epoch_loss)
        # scheduler.step()
        # run.log({"lr": scheduler.get_last_lr()[-1]})

        if config.save_checkpoint and epoch % config.checkpoint_per_epochs == 0:
            checkpoint_file = os.path.join(config.checkpoint_dir, f'epoch{epoch}.pth')
            checkpoint = {
                'model_state_dict': net.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'epoch': epoch
            }
            torch.save(checkpoint, checkpoint_file)

    #######################################################################################
    # Test
    print('==> Testing ..')

    # Training Set (Fitting)
    print('==> Testing on Training Set ..')
    collector = ResultsCollector(config.keypoints, config.mixed_loss, coordinate_adjuster)
    test_epoch(net, train_loader, collector, device=config.device, dtype=config.dtype)
    write_results_csv(collector, os.path.join(config.checkpoint_dir, 'results_train_set.csv'))

    # Validation Set (Generalization)
    print('==> Testing on Validation Set ..')
    collector = ResultsCollector(config.keypoints, config.mixed_loss, coordinate_adjuster)
    test_epoch(net, val_loader, collector, device=config.device, dtype=config.dtype)
    write_results_csv(collector, os.path.join(config.checkpoint_dir, 'results_test_set.csv'))

    print('==> All done.')
