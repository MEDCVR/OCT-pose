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
from lib.data_transforms import transform_StandardMIP
from lib.metrics import MetricsCalcRegressionMIP, write_results_csv
from lib.mixup import Mixup
from lib.solver import train_epoch, val_epoch, test_epoch
from utils.augmentation import RandomFlip, RandomShift, RandomIntensity, RandomContrast, RandomOcclusion
from keypoints.keypoint_calculations import calc_targets_np
from efficientnet import EfficientNetB7Regression
import matplotlib.pyplot as plt


def visualize_input(train_loader):
    # Get single batch
    dataiter = iter(train_loader)
    batch = next(dataiter)  # Get full batch

    # Unpack correctly based on your transform function
    images, labels, metrics = batch  # Unpack all three values

    # Get first image and label from batch
    first_image = images[0]  # Shape will be [C, H, W]
    first_label = labels[0]

    print("Image shape:", first_image.shape)
    print("Label:", first_label)
    print("Metrics:", metrics)  # First item's metrics
    
    # Get first image and position
    first_image = images[0].numpy()  # Shape is [H, W, 3]
    position = metrics['position'][0].numpy()

    # Create figure with subplots
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    fig.suptitle(f'Position: x={position[0]:.2f}, y={position[1]:.2f}, z={position[2]:.2f}')

    # Plot each channel
    channel_names = ['Red Channel', 'Green Channel', 'Blue Channel']
    for i in range(3):
        im = axes[i].imshow(first_image[:, :, i], cmap='gray')
        axes[i].set_title(channel_names[i])
        plt.colorbar(im, ax=axes[i])
        axes[i].axis('on')

    plt.tight_layout()
    plt.show()
    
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
        name="EffNet-MIP",
        config=asdict(config),
        tags=["EfficientNet", "Real", "pretrained" if config.is_model_pretrained else "not pretrained"],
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
        dataset = RealDataset(config.data_root, config.black_threshold, config.white_threshold)
        print("Dataset", len(dataset))
    else:
        print(f"==> Creating Synthetic Dataset STLs V3. Data Root: {config.data_root}")
        dataset = RealDataset(config.data_root)

    train_set, val_set = uniform_split(dataset, config.val_split, {})
    print(f"Train set size: {len(train_set)}, Val set size: {len(val_set)}")
    print(f"Train set indices: {train_set.indices}")
    print(f"Val set indices: {val_set.indices}")
    
    augmentations = []

    train_set.dataset.transform = partial(transform_StandardMIP, 
                                          config=config, augmentations=augmentations)
    val_set.dataset.transform = partial(transform_StandardMIP,
                                        config=config, augmentations=[])
    
    train_loader = DataLoader(train_set, batch_size=config.batch_size,
                              shuffle=True, num_workers=config.loader_num_workers, collate_fn=None)
    val_loader = DataLoader(val_set, batch_size=config.batch_size,
                            shuffle=False, num_workers=config.loader_num_workers)
    
    #visualize_input(train_loader)
    
    #######################################################################################
    # Initialize the model
    net = EfficientNetB7Regression()
    net = net.to(config.device)  # Move model to CUDA if available
    # print(net)
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(net.parameters(), lr=config.lr)
    
    # Freeze base layers initially
    for param in net.base.features.parameters():
        param.requires_grad = False
    
    metrics_calc_train = MetricsCalcRegressionMIP(run, "train")
    metrics_calc_val = MetricsCalcRegressionMIP(run, "val")
    
    start_epoch = config.start_epoch
    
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
            
    # # Training loop
    # def train_model(model, dataloader, optimizer, criterion, num_epochs=10, device='cuda'):
    #     model.to(device)
    #     for epoch in range(num_epochs):
    #         model.train()
    #         running_loss = 0.0
    #         for inputs, labels in dataloader:
    #             inputs, labels = inputs.to(device), labels.to(device)
    
    #             # Zero gradients
    #             optimizer.zero_grad()
    
    #             # Forward pass
    #             outputs = model(inputs)
    #             loss = criterion(outputs, labels)
    
    #             # Backward pass and optimization
    #             loss.backward()
    #             optimizer.step()
    
    #             running_loss += loss.item()
    
    #         print(f"Epoch {epoch+1}/{num_epochs}, Loss: {running_loss/len(dataloader):.4f}")
    
    # # training call
    # train_model(model, train_loader, optimizer, criterion, num_epochs=10)
    