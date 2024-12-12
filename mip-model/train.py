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
from efficientnetB7 import EfficientNetB7Regression
from efficientnetB0 import EfficientNetB0Regression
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
        name="EffNetB0-9-Selective-MultiMIP",
        config=asdict(config),
        tags=["EfficientNet", "Real", "9C-Selective", "pretrained" if config.is_model_pretrained else "not pretrained"],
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
        print("Dataset", len(dataset))
    else:
        print(f"==> Creating Synthetic Dataset STLs V3. Data Root: {config.data_root}")
        dataset = STLKeypointsDatasetV3(config.data_root)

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
    metrics_calc_train = MetricsCalcRegressionMIP(run, "train")
    metrics_calc_val = MetricsCalcRegressionMIP(run, "val")
    
    # Initialize the model
    net = EfficientNetB0Regression(in_channels=9, dropout_rate=config.dropout_rate)
    net = net.to(config.device)
    
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(net.parameters(), lr=config.lr)
    
    # Training stages
    training_stages = [
    {
        'epochs': 50,  # Initial frozen training
        'lr': config.lr_initial,
        'unfreeze_stages': 0,
        'description': 'Initial training (frozen backbone)'
    },
    {
        'epochs': 150,  # Stage 1: Unfreeze last few layers
        'lr': config.lr_finetune,
        'unfreeze_stages': 3,
        'description': 'Fine-tuning (last 3 stages)'
    },
    {
        'epochs': 300,  # Stage 2: Unfreeze more layers
        'lr': config.lr_finetune * 0.5,
        'unfreeze_stages': 6,
        'description': 'Fine-tuning (last 6 stages)'
    },
    {
        'epochs': 500,  # Stage 3: Full fine-tuning
        'lr': config.lr_finetune * 0.1,
        'unfreeze_stages': -1,  # All layers
        'description': 'Full fine-tuning'
    }
]

total_epochs = sum(stage['epochs'] for stage in training_stages)
current_epoch = 0

for stage in training_stages:
    print(f"\nStarting {stage['description']}")
    
    # Update model unfreezing
    net.unfreeze_stages(stage['unfreeze_stages'])
    
    # Optimizer with different learning rates
    param_groups = [
        {'params': net.input_layer.parameters(), 'lr': stage['lr'] * 10},
        {'params': net.base.classifier.parameters(), 'lr': stage['lr'] * 5},
        {'params': net.base.features[1:].parameters(), 'lr': stage['lr']}
    ]
    
    optimizer = torch.optim.AdamW(param_groups, weight_decay=config.weight_decay)
    
    # Train for this stage's epochs
    for epoch in tqdm(range(stage['epochs'])):
        train_epoch(net, criterion, optimizer, train_loader,
                   device=config.device, dtype=config.dtype,
                   logger=metrics_calc_train)
        
        metrics_calc_train.log_epoch()
        
        val_epoch(net, criterion, val_loader,
                 device=config.device, dtype=config.dtype,
                 logger=metrics_calc_val)
        val_loss = metrics_calc_val.log_epoch()
        
        # Save checkpoints
        if config.save_checkpoint and (epoch + current_epoch) % config.checkpoint_per_epochs == 0:
            checkpoint_file = os.path.join(config.checkpoint_dir, 
                                        f'stage{len(training_stages)}_epoch{epoch+current_epoch}.pth')
            
            # Create checkpoint dict with safe loss access
            checkpoint_dict = {
                'epoch': current_epoch + epoch,
                'model_state_dict': net.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
            }
            
            # Add losses if available
            if hasattr(metrics_calc_train, 'losses') and len(metrics_calc_train.losses) > 0:
                checkpoint_dict['train_loss'] = metrics_calc_train.losses[-1]
            if val_loss is not None:
                checkpoint_dict['val_loss'] = val_loss
                
            torch.save(checkpoint_dict, checkpoint_file)
            print(f"Saved checkpoint: {checkpoint_file}")
        
    current_epoch += stage['epochs']
            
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
    