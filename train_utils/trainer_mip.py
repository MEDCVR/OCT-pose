from tqdm import tqdm
import torch
import os
import matplotlib.pyplot as plt
import numpy as np
from config_utils import EulerEstimation

class TrainerMIP():

    def __init__(self, config, model, optimizer, criterion, metrics_func=None, scheduler=None, wandb_run=None):
        self.config = config
        self.net = model
        self.criterion = criterion
        self.scheduler = scheduler
        self.wandb_run = wandb_run

        # Set metrics checking flag
        if metrics_func is not None:
            self.check_outputs = True
            self.metrics_func = metrics_func
        else:
            self.check_outputs = False
            self.metrics_func = None

        # Training stages
        self.training_stages = [
            {
                'epochs': 20,  # Initial frozen training
                'lr': config.lr_initial,
                'unfreeze_stages': 0,
                'description': 'Initial training (frozen backbone)'
            },
            {
                'epochs': 50,  # Stage 1: Unfreeze last few layers
                'lr': config.lr_finetune,
                'unfreeze_stages': 3,
                'description': 'Fine-tuning (last 3 stages)'
            },
            {
                'epochs': 100,  # Stage 2: Unfreeze more layers
                'lr': config.lr_finetune * 0.5,
                'unfreeze_stages': 6,
                'description': 'Fine-tuning (last 6 stages)'
            },
            {
                'epochs': 200,  # Stage 3: Full fine-tuning
                'lr': config.lr_finetune * 0.1,
                'unfreeze_stages': -1,  # All layers
                'description': 'Full fine-tuning'
            }
        ]

        self.total_epochs = sum(stage['epochs'] for stage in self.training_stages)
        self.current_epoch = 0


    def train_epoch(self, model, criterion, optimizer, train_loader, 
                    device=torch.device('cuda'), dtype=torch.float):
        model.train()
        train_running_loss = 0.0
        counter = 0

        # Calculate the number of batches
        num_batches = int(len(train_loader.dataset)/train_loader.batch_size)
        
        for batch_idx, data in tqdm(enumerate(train_loader), total=num_batches, desc="Training batches", leave=False):
            counter += 1
            inputs, targets = data['input'], data['target'].to(self.config.device)
            
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            loss.backward()
            optimizer.step()
            
            train_running_loss += loss.detach().item()
                
        return train_running_loss/counter

    def validate(self, model, criterion, val_loader, 
                device=torch.device('cuda'), dtype=torch.float):
        model.eval()
        
        valid_running_loss = 0.0
        distances = 0.0
        rx = 0
        ry = 0
        rz = 0
        wrist_angles = 0.0
        finger_angles = 0.0
        counter = 0
        
        # Calculate the number of batches
        num_batches = int(len(val_loader.dataset)/val_loader.batch_size)
        
        with torch.no_grad():
            for i, data in tqdm(enumerate(val_loader), total=num_batches, desc="Validation batches", leave=False):
                counter += 1
                inputs, targets, metrics_dict = data['input'], data['target'].to(self.config.device), data["metrics_dict"]

                
                outputs = model(inputs)
                loss = criterion(outputs, targets)
                valid_running_loss += loss.detach().item()
                
                if self.check_outputs and metrics_dict is not None:
                    if not self.config.estimate_euler_angles:
                        d_err, theta1_err, theta2_err = self.metrics_func(outputs, metrics_dict, self.config)
                        distances += d_err
                        wrist_angles += theta1_err
                        finger_angles += theta2_err
                    else:
                        d_err, rx_err, ry_err, rz_err, theta1_err, theta2_err = self.metrics_func(outputs, metrics_dict, self.config)
                        distances += d_err
                        rx += rx_err
                        ry += ry_err
                        rz += rz_err
                        wrist_angles += theta1_err
                        finger_angles += theta2_err
        
        valid_loss = valid_running_loss/counter
        if self.check_outputs:
            if not self.config.estimate_euler_angles:
                return valid_loss, distances/counter, wrist_angles/counter, finger_angles/counter
            else:
                return valid_loss, distances/counter, rx/counter, ry/counter, rz/counter, wrist_angles/counter, finger_angles/counter
        else:
            return valid_loss

    def train(self, train_loader, train_data, valid_loader, valid_data, savename):
        
        print('Initializing training...')
        if self.config.load_checkpoint is not None:
            checkpoint = torch.load(self.config.load_checkpoint)
            self.net.load_state_dict(checkpoint['model_state_dict'])
            epoch_start = checkpoint['epoch']
            self.criterion = checkpoint.get('loss', self.criterion)
        else:
            epoch_start = 0

        if self.config.save_checkpoint:
            model_save_dir = os.path.join(self.config.checkpoint_dir, savename)
            save_dir = os.path.join(self.config.checkpoint_dir, savename, self.config.date_time)
            os.makedirs(model_save_dir, exist_ok=True)
            os.makedirs(save_dir, exist_ok=True)

        # Initialize tracking lists
        train_loss = []
        val_loss = []
        if self.check_outputs:
            distances = []
            wrist_angles = []
            rx = []
            ry = []
            rz = []
            finger_angles = []

        # Loop through training stages
        for stage_idx, stage in enumerate(self.training_stages):
            print(f"\nStarting {stage['description']}")
            
            # Update model unfreezing
            self.net.unfreeze_stages(stage['unfreeze_stages'])
            
            # Optimizer with different learning rates
            if hasattr(self.net, 'multi_view') and self.net.multi_view:
                # For multi-view mode, use the relevant modules:
                print("Using multi-view mode")
                param_groups = [
                    {'params': self.net.view_mapping.parameters(), 'lr': stage['lr'] * 10},
                    {'params': self.net.reg_head.parameters(), 'lr': stage['lr'] * 5},
                    {'params': self.net.feature_extractor.parameters(), 'lr': stage['lr']},
                    {'params': self.net.fusion.parameters(), 'lr': stage['lr']},
                    {'params': self.net.channel_attention.parameters(), 'lr': stage['lr']}
                ]
            else:
                # Original single-view parameter groups
                print("Using 3 channel view mode")
                param_groups = [
                    {'params': self.net.input_layer.parameters(), 'lr': stage['lr'] * 10},
                    {'params': self.net.base.classifier.parameters(), 'lr': stage['lr'] * 5},
                    {'params': self.net.base.features[1:].parameters(), 'lr': stage['lr']}
    ]
            
            optimizer = torch.optim.AdamW(param_groups, weight_decay=self.config.weight_decay)
            
            # Train for this stage's epochs
            for epoch in range(stage['epochs']):
                print(f"Epoch {self.current_epoch + 1}/{self.total_epochs}")
                
                # Training step
                train_epoch_loss = self.train_epoch(
                    self.net, self.criterion, optimizer, train_loader,
                    device=self.config.device, dtype=self.config.dtype
                )
                
                # Validation step with metrics
                if self.check_outputs:
                    if not self.config.estimate_euler_angles:
                        val_epoch_loss, d_err, a1_err, a2_err = self.validate(
                            self.net, self.criterion, valid_loader,
                            device=self.config.device, dtype=self.config.dtype
                        )
                        distances.append(d_err)
                        wrist_angles.append(a1_err)
                        finger_angles.append(a2_err)
                    else:
                        val_epoch_loss, d_err, rx_err, ry_err, rz_err, a1_err, a2_err = self.validate(
                            self.net, self.criterion, valid_loader,
                            device=self.config.device, dtype=self.config.dtype
                        )
                        distances.append(d_err)
                        rx.append(rx_err)
                        ry.append(ry_err)
                        rz.append(rz_err)
                        wrist_angles.append(a1_err)
                        finger_angles.append(a2_err)
                else:
                    val_epoch_loss = self.validate(
                        self.net, self.criterion, valid_loader,
                        device=self.config.device, dtype=self.config.dtype
                    )
                
                train_loss.append(train_epoch_loss)
                val_loss.append(val_epoch_loss)
                
                # Print metrics
                print(f"Train Loss: {train_epoch_loss:.4f}")
                print(f'Val Loss: {val_epoch_loss:.4f}')
                
                if self.check_outputs:
                    # Log metrics to wandb
                    if self.wandb_run is not None:
                        if not self.config.estimate_euler_angles:
                            self.wandb_run.log({
                                f"train/loss": train_epoch_loss,
                                f"val/loss": val_epoch_loss,
                                f"val/pos_error_mm": d_err,
                                f"val/theta1_avg_error": a1_err,
                                f"val/theta2_avg_error": a2_err,
                                f"epoch": self.current_epoch
                            })
                        else:
                            self.wandb_run.log({
                                f"train/loss": train_epoch_loss,
                                f"val/loss": val_epoch_loss,
                                f"val/pos_error_mm": d_err,
                                f"val/rx_err_": rx_err,
                                f"val/ry_err_": ry_err,
                                f"val/rz_err_": rz_err,
                                f"val/theta1_avg_error": a1_err,
                                f"val/theta2_avg_error": a2_err,
                                f"epoch": self.current_epoch
                            })
                    # Print detailed metrics
                    print('Keypoint Distance Error:', d_err, 'mm')
                    if self.config.estimate_euler_angles:
                        print('Rx Error:', rx_err, 'degrees')
                        print('Ry Error:', ry_err, 'degrees')
                        print('Rz Error:', rz_err, 'degrees')
                    print('Theta1 Error:', a1_err, 'degrees')
                    print('Theta2 Error:', a2_err, 'degrees')
                else:
                    if self.wandb_run is not None:
                        self.wandb_run.log({
                            f"train/loss": train_epoch_loss,
                            f"val/loss": val_epoch_loss,
                            f"epoch": self.current_epoch
                        })
                
                # Save checkpoint periodically
                if self.config.save_checkpoint and (self.current_epoch + 1) % self.config.checkpoint_interval == 0:
                    checkpoint_file = os.path.join(save_dir, f'{savename}_stage{stage_idx+1}_epoch{self.current_epoch+1}.pth')
                    
                    checkpoint_dict = {
                        'epoch': self.current_epoch + 1,
                        'model_state_dict': self.net.state_dict(),
                        'optimizer_state_dict': optimizer.state_dict(),
                        'loss': self.criterion,
                    }
                    
                    torch.save(checkpoint_dict, checkpoint_file)
                    print(f"Saved checkpoint: {checkpoint_file}")
                
                # Increment epoch counter
                self.current_epoch += 1
        
        # Create output directory if needed
        if not os.path.exists(self.config.output_dir):
            os.makedirs(self.config.output_dir)
        
        # Plot losses
        plt.figure(figsize=(10, 7))
        plt.plot(train_loss, color='orange', label='train loss')
        plt.plot(val_loss, color='red', label='validataion loss')
        plt.xlabel('Epochs')
        plt.ylabel('Loss')
        plt.legend()
        plt.savefig(f"{self.config.output_dir}/loss_{savename}_{self.config.date_time}.png")
        
        # Plot metrics if available
        if self.check_outputs:
            plt.figure(figsize=(10, 7))
            plt.title('Distance and Joint Angle Errors for ' + savename)
            plt.subplot(1, 2, 1)
            plt.plot(distances)
            plt.xlabel('Epochs')
            plt.ylabel('Distance Error (mm)')
            plt.subplot(1, 2, 2)
            plt.plot(wrist_angles, label='Wrist Angle')
            plt.plot(finger_angles, label='Finger Angles')
            plt.xlabel('Epochs')
            plt.ylabel('Angular Error (degrees)')
            plt.legend()
            plt.savefig(f"{self.config.output_dir}/metrics_{savename}_{self.config.date_time}.png")
            
            # Plot rotation errors if available
            if self.config.estimate_euler_angles:
                plt.figure(figsize=(10, 7))
                plt.title('Rotation Errors for ' + savename)
                plt.plot(rx, label='Rx Error')
                plt.plot(ry, label='Ry Error')
                plt.plot(rz, label='Rz Error')
                plt.xlabel('Epochs')
                plt.ylabel('Rotation Error (degrees)')
                plt.legend()
                plt.savefig(f"{self.config.output_dir}/rotation_errors_{savename}_{self.config.date_time}.png")
        
        print('TRAINING COMPLETE')