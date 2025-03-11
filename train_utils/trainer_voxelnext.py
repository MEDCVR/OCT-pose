import torch
from tqdm import tqdm
import matplotlib.pyplot as plt
import numpy as np
import os
import time
import torch.nn as nn
from torch.nn.utils import clip_grad_norm_
try:
    from torch.amp import GradScaler  # Newer versions (2.1+)
except ImportError:
    from torch.cuda.amp import GradScaler  # Older versions (≤2.0)

class Trainer():

    def __init__(self, config, model, optimizer, criterion, scheduler=None, metrics_func=None, wandb_run=None):
        self.config = config
        self.model = model
        self.optimizer = optimizer
        self.criterion = criterion
        self.scheduler = scheduler
        self.metrics_func = metrics_func
        self.wandb_run = wandb_run
        if metrics_func is not None:
            self.check_outputs = True
        else:
            self.check_outputs = False
            

    def __fit(self, dataloader, data):
        print('Training')
        self.model.train()
        self.model.cuda()

        train_running_loss = 0.0
        hm_loss_tot = 0.0
        reg_loss_tot = 0.0
        counter = 0
        # calculate the number of batches
        num_batches = int(len(data)/dataloader.batch_size)
        scaler = GradScaler()

        for i, data in tqdm(enumerate(dataloader), total=num_batches):
            counter += 1
            with torch.cuda.device(self.config.device):
                input, target, vol_shape = data['input'], data['target_keypoints'].to(self.config.device), data['vol_shape']

                self.optimizer.zero_grad()
                input_hm, input_reg, target_hm, target_reg, pred_rot, target_rot = self.model(input, vol_shape, target)               
                loss, hm_loss, reg_loss = self.criterion(input_hm, input_reg, target_hm, target_reg, pred_rot, target_rot)
                
                train_running_loss += loss.detach().item()
                hm_loss_tot += hm_loss.detach().item()
                reg_loss_tot += reg_loss.detach().item()
                                
                scaler.scale(loss).backward()
                scaler.unscale_(self.optimizer)
                clip_grad_norm_(self.model.parameters(), 36)
                scaler.step(self.optimizer)
                scaler.update()

        train_loss = train_running_loss/counter
        return train_loss, hm_loss_tot/counter, reg_loss_tot/counter


    def __validate(self, dataloader, dataset):
        print('Validating')
        self.model.eval()

        valid_running_loss = 0.0
        distances = 0.0
        rx = 0
        ry = 0
        rz = 0
        wrist_angles = 0.0
        finger_angles = 0.0
        counter = 0
        hm_loss_tot = 0.0
        reg_loss_tot = 0.0

        rot_err_tot = 0.0
        # calculate the number of batches
        num_batches = int(len(dataset)/dataloader.batch_size)
        with torch.no_grad():
            for i, data in tqdm(enumerate(dataloader), total=num_batches):
                counter += 1
                input, target, metrics_dict, vol_shape = data['input'], data['target_keypoints'].to(self.config.device), \
                                             data["metrics_dict"], data['vol_shape']

                outputs, pred_hm, pred_reg, target_hm, target_reg, pred_rot, target_rot = self.model(input, vol_shape, target)
                loss, hm_loss, reg_loss = self.criterion(pred_hm, pred_reg, target_hm, target_reg, pred_rot, target_rot)                
                valid_running_loss += loss.detach().item()
                hm_loss_tot += hm_loss.detach().item()
                reg_loss_tot += reg_loss.detach().item()

                if self.check_outputs:
                    if not self.config.estimate_euler_angles:
                        d_err, theta1_err, theta2_err = self.metrics_func(outputs, metrics_dict, self.config)
                        distances += d_err
                        wrist_angles += theta1_err
                        finger_angles += theta2_err
                    else:
                        d_err, rx_err, ry_err, rz_err, theta1_err, theta2_err, rot_err = self.metrics_func(outputs, metrics_dict, self.config)
                        distances += d_err
                        rx += rx_err
                        ry += ry_err
                        rz += rz_err
                        wrist_angles += theta1_err
                        finger_angles += theta2_err

                        rot_err_tot += rot_err

        valid_loss = valid_running_loss/counter
        valid_hm_loss = hm_loss_tot/counter
        valid_reg_loss = reg_loss_tot/counter
        if self.check_outputs:
            if self.config.estimate_euler_angles:
                return valid_loss, valid_hm_loss, valid_reg_loss, distances/counter, rx/counter, ry/counter, rz/counter, wrist_angles/counter, finger_angles/counter, rot_err_tot/counter
            else:
                return valid_loss, valid_hm_loss, valid_reg_loss, distances/counter, wrist_angles/counter, finger_angles/counter 
        else:
            return valid_loss


    def train(self, train_loader, train_data, valid_loader, valid_data, savename):
        print('Initializing training...')
        if self.config.load_checkpoint is not None:
            checkpoint = torch.load(self.config.load_checkpoint)
            self.model.load_state_dict(checkpoint['model_state_dict'])
            self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
            epoch_start = checkpoint['epoch']
            #self.criterion = checkpoint['loss']
            epoch_start = 0
        else:
            epoch_start = 0

        if self.config.save_checkpoint:
            model_save_dir = os.path.join(self.config.checkpoint_dir, savename)
            save_dir = os.path.join(self.config.checkpoint_dir, savename, self.config.date_time)
            if not os.path.exists(model_save_dir):
                os.mkdir(model_save_dir)
            os.mkdir(save_dir)

        train_loss = []
        val_loss = []
        if self.check_outputs:
            distances = []
            wrist_angles = []
            rx = []
            ry = []
            rz = []
            finger_angles = []
            hm_losses = []
            reg_losses = []
        for epoch in range(epoch_start, self.config.epochs_num):
            print(f"Epoch {epoch+1} of {self.config.epochs_num}")
            
            train_epoch_loss, hm_loss_train, reg_loss_train = self.__fit(train_loader, train_data)
            if self.check_outputs:
                if not self.config.estimate_euler_angles:
                    val_epoch_loss, val_hm_loss, val_reg_loss, d_err, a1_err, a2_err = self.__validate(valid_loader, valid_data)
                    distances.append(d_err)
                    wrist_angles.append(a1_err)
                    finger_angles.append(a2_err)
                else:
                    val_epoch_loss, val_hm_loss, val_reg_loss, d_err, rx_err, ry_err, rz_err, a1_err, a2_err, rot_err = self.__validate(valid_loader, valid_data)
                    distances.append(d_err)
                    rx.append(rx_err)
                    ry.append(ry_err)
                    rz.append(rz_err)
                    wrist_angles.append(a1_err)
                    finger_angles.append(a2_err)
            else:
                val_epoch_loss = self.__validate(valid_loader, valid_data)
            
            train_loss.append(train_epoch_loss)
            val_loss.append(val_epoch_loss)
            print(f"Train Loss: {train_epoch_loss:.12f}")
            print(f"HM Loss Valid: {val_hm_loss:.12f}")
            print(f"Reg Loss Valid: {val_reg_loss:.12f}")
            print(f'Val Loss: {val_epoch_loss:.12f}')

            if self.check_outputs:
                print('Keypoint Distance Error:', d_err, 'mm') 
                print('Theta1 Error:', a1_err, 'degrees')
                print('Theta2 Error:', a2_err, 'degrees')
                if self.config.estimate_euler_angles:
                    print('Rx Error:', rx_err, 'degrees')
                    print('Ry Error:', ry_err, 'degrees')
                    print('Rz Error:', rz_err, 'degrees')

                    print('Rot error', rot_err, 'degrees')
                    if self.wandb_run is not None:
                        self.wandb_run.log({
                            f"train/loss": train_epoch_loss,
                            f"train/hm_loss" : hm_loss_train,
                            f"train/reg_loss" : reg_loss_train,
                            f"val/loss": val_epoch_loss,
                            f"val/pos_error_mm": d_err,
                            f"val/theta1_avg_error": a1_err,
                            f"val/theta2_avg_error": a2_err,
                            f"val/hm_loss": val_hm_loss,
                            f"val/reg_loss": val_reg_loss,
                            f"val/rx_err_": rx_err,
                            f"val/ry_err_": ry_err,
                            f"val/rz_err_": rz_err,
                            f"val/rot_err": rot_err
                        })
                elif not self.config.estimate_euler_angles and self.wandb_run is not None:
                    self.wandb_run.log({
                            f"train/loss": train_epoch_loss,
                            f"train/hm_loss" : hm_loss_train,
                            f"train/reg_loss" : reg_loss_train,
                            f"val/loss": val_epoch_loss,
                            f"val/pos_error_mm": d_err,
                            f"val/theta1_avg_error": a1_err,
                            f"val/theta2_avg_error": a2_err,
                            f"val/hm_loss": val_hm_loss,
                            f"val/reg_loss": val_reg_loss,
                        })       
            else:
                if self.wandb_run is not None:
                    self.wandb_run.log({
                        f"train/loss": train_epoch_loss,
                        f"val/loss": val_epoch_loss,
                    })


            if self.scheduler is not None:
                self.scheduler.step()
                print('Learning rate:', self.optimizer.param_groups[0]['lr'])

            if epoch % self.config.checkpoint_interval == 0 and self.config.save_checkpoint:
                torch.save({
                            'epoch': epoch,
                            'model_state_dict': self.model.state_dict(),
                            'optimizer_state_dict': self.optimizer.state_dict(),
                            'loss': self.criterion,
                            }, save_dir + '/' + savename + '_' + str(epoch) + '.pth')
            
        if not os.path.exists(self.config.output_dir):
            os.mkdir(self.config.output_dir)
        # loss plots
        plt.figure(figsize=(10, 7))
        plt.plot(train_loss, color='orange', label='train loss')
        plt.plot(val_loss, color='red', label='validataion loss')
        plt.xlabel('Epochs')
        plt.ylabel('Loss')
        plt.legend()
        plt.savefig(f"{self.config.output_dir}/loss_{savename + self.config.date_time}.png")

        if self.check_outputs:
            plt.figure(2)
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
            plt.savefig(f"{self.config.output_dir}/metrics_{savename + self.config.date_time}.png")

        plt.show()

        print('DONE TRAINING')