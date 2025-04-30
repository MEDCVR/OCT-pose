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
        # Optimizer is now passed directly and used throughout
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.wandb_run = wandb_run

        # Set metrics checking flag
        if metrics_func is not None:
            self.check_outputs = True
            self.metrics_func = metrics_func
        else:
            self.check_outputs = False
            self.metrics_func = None

        # Removed training_stages and related attributes
        # self.total_epochs = config.epochs_num # Use config directly
        # self.current_epoch = 0 # Not needed, use loop variable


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
            
            # --- Apply Gradient Clipping ---
            # Clips the norm of the overall gradient across all parameters
            # torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=10.0)
            
            optimizer.step()
            
            if isinstance(self.scheduler, torch.optim.lr_scheduler.OneCycleLR):
                self.scheduler.step()
                #print(f"Batch {batch_idx + 1}/{num_batches}, Learning Rate: {optimizer.param_groups[0]['lr']:.6f}")
                
            train_running_loss += loss.detach().item()

        return train_running_loss/counter

    def validate(self, model, criterion, val_loader,
                device=torch.device('cuda'), dtype=torch.float):
        model.eval()

        valid_running_loss = 0.0
        distances = 0.0
        rx = 0.0 # Initialize as float
        ry = 0.0 # Initialize as float
        rz = 0.0 # Initialize as float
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
                    # Ensure metrics_func returns the correct number of values based on config
                    if not self.config.estimate_euler_angles:
                        # Expecting 3 return values: d_err, theta1_err, theta2_err
                        metrics_results = self.metrics_func(outputs, metrics_dict, self.config)
                        if len(metrics_results) != 3:
                            raise ValueError(f"Expected 3 metric results when estimate_euler_angles is False, but got {len(metrics_results)}")
                        d_err, theta1_err, theta2_err = metrics_results
                        distances += d_err
                        wrist_angles += theta1_err
                        finger_angles += theta2_err
                    else:
                        # Expecting 6 return values: d_err, rx_err, ry_err, rz_err, theta1_err, theta2_err
                        metrics_results = self.metrics_func(outputs, metrics_dict, self.config)
                        if len(metrics_results) != 6:
                             raise ValueError(f"Expected 6 metric results when estimate_euler_angles is True, but got {len(metrics_results)}")
                        d_err, rx_err, ry_err, rz_err, theta1_err, theta2_err = metrics_results
                        distances += d_err
                        rx += rx_err
                        ry += ry_err
                        rz += rz_err
                        wrist_angles += theta1_err
                        finger_angles += theta2_err

        valid_loss = valid_running_loss/counter
        if self.check_outputs:
            # Return values consistent with the metrics calculated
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
            # Load optimizer state if available
            if 'optimizer_state_dict' in checkpoint:
                self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
            epoch_start = checkpoint['epoch'] + 1 # Start from the next epoch
            self.criterion = checkpoint.get('loss', self.criterion) # Load loss if saved
            print(f"Resuming training from epoch {epoch_start}")
        else:
            epoch_start = 0
            print("Starting training from scratch.")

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
            rx_list = [] # Renamed to avoid conflict
            ry_list = [] # Renamed to avoid conflict
            rz_list = [] # Renamed to avoid conflict
            finger_angles = []

        # Use the optimizer passed during initialization
        optimizer = self.optimizer

        # Single training loop for the total number of epochs
        print(f"\nStarting training for {self.config.epochs_num} epochs")
        for epoch in range(epoch_start, self.config.epochs_num):
            print(f"Epoch {epoch + 1}/{self.config.epochs_num}")

            # Training step
            train_epoch_loss = self.train_epoch(
                self.net, self.criterion, optimizer, train_loader,
                device=self.config.device, dtype=self.config.dtype
            )

            # Validation step with metrics
            if self.check_outputs:
                # Call validate and unpack results based on config
                val_results = self.validate(
                    self.net, self.criterion, valid_loader,
                    device=self.config.device, dtype=self.config.dtype
                )
                val_epoch_loss = val_results[0]

                if not self.config.estimate_euler_angles:
                    # Expecting 4 return values: loss, d_err, a1_err, a2_err
                    if len(val_results) != 4:
                         raise ValueError(f"Validation returned {len(val_results)} values, expected 4 when estimate_euler_angles is False.")
                    _, d_err, a1_err, a2_err = val_results
                    distances.append(d_err)
                    wrist_angles.append(a1_err)
                    finger_angles.append(a2_err)
                else:
                    # Expecting 7 return values: loss, d_err, rx_err, ry_err, rz_err, a1_err, a2_err
                    if len(val_results) != 7:
                         raise ValueError(f"Validation returned {len(val_results)} values, expected 7 when estimate_euler_angles is True.")
                    _, d_err, rx_err, ry_err, rz_err, a1_err, a2_err = val_results
                    distances.append(d_err)
                    rx_list.append(rx_err)
                    ry_list.append(ry_err)
                    rz_list.append(rz_err)
                    wrist_angles.append(a1_err)
                    finger_angles.append(a2_err)
            else:
                # Only loss is returned
                val_epoch_loss = self.validate(
                    self.net, self.criterion, valid_loader,
                    device=self.config.device, dtype=self.config.dtype
                )

            train_loss.append(train_epoch_loss)
            val_loss.append(val_epoch_loss)

            # Apply learning rate scheduler step if available
            # if self.scheduler:
            #     self.scheduler.step()

            # Print metrics
            print(f"Train Loss: {train_epoch_loss:.4f}")
            print(f'Val Loss: {val_epoch_loss:.4f}')

            log_dict = {
                f"train/loss": train_epoch_loss,
                f"val/loss": val_epoch_loss,
                f"epoch": epoch
            }
            if self.scheduler:
                 log_dict["train/lr"] = optimizer.param_groups[0]['lr'] # Log current LR
                 print(f'Learning Rate: {optimizer.param_groups[0]["lr"]:.6f}')

            if self.check_outputs:
                log_dict[f"val/pos_error_mm"] = d_err
                log_dict[f"val/theta1_avg_error"] = a1_err
                log_dict[f"val/theta2_avg_error"] = a2_err
                print(f'Keypoint Distance Error: {d_err:.4f} mm')
                print(f'Wrist Angle Error: {a1_err:.4f} deg')
                print(f'Finger Angle Error: {a2_err:.4f} deg')

                if self.config.estimate_euler_angles:
                    log_dict[f"val/rx_err_"] = rx_err
                    log_dict[f"val/ry_err_"] = ry_err
                    log_dict[f"val/rz_err_"] = rz_err
                    print(f'Rotation X Error: {rx_err:.4f} deg')
                    print(f'Rotation Y Error: {ry_err:.4f} deg')
                    print(f'Rotation Z Error: {rz_err:.4f} deg')

                # Log metrics to wandb
                if self.wandb_run is not None:
                    self.wandb_run.log(log_dict)

            else: # Only log losses if not checking outputs
                 if self.wandb_run is not None:
                    self.wandb_run.log(log_dict)


            # Save checkpoint periodically and at the end
            if self.config.save_checkpoint and (epoch % self.config.checkpoint_interval == 0 or epoch == self.config.epochs_num - 1):
                checkpoint_path = os.path.join(save_dir, f'{savename}_{epoch}.pth')
                torch.save({
                    'epoch': epoch,
                    'model_state_dict': self.net.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'loss': self.criterion,
                }, checkpoint_path)
                print(f"Checkpoint saved to {checkpoint_path}")

        print('Finished Training')
        # Create output directory if needed (Consider moving this or removing if plots are not generated here)
        # output_dir = os.path.join(self.config.output_dir, savename, self.config.date_time)
        # os.makedirs(output_dir, exist_ok=True)
        # Plotting logic can be added here if needed, using the collected lists (train_loss, val_loss, distances, etc.)