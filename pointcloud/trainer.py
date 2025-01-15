#import sys
#sys.path.append('/home/microlab/Erik/pose')
import torch
from tqdm import tqdm
import matplotlib.pyplot as plt
import numpy as np
import os
import torch.nn as nn
from torch.nn.utils import clip_grad_norm_
from pointcloud.new_models.loss_funcs import GradNormLoss

class Trainer():

    def __init__(self, config, model, optimizer, criterion, mm_per_vox, scheduler=None, metrics_func=None, wandb_run=None):
        self.config = config
        self.model = model
        self.optimizer = optimizer
        self.criterion = criterion
        self.grad_norm = GradNormLoss(num_losses=2, alpha=3)
        self.scheduler = scheduler
        self.metrics_func = metrics_func
        self.wandb_run = wandb_run
        if metrics_func is not None:
            self.check_outputs = True
        else:
            self.check_outputs = False

        #size_vox_np = np.array(config.voxel_volume_shape)
        #size_mm_np = np.array(config.physical_volume_shape)
        self.mm_per_vox = mm_per_vox

        self.val_criterion = nn.SmoothL1Loss(beta=0.05)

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
        scaler = torch.amp.GradScaler()

        for i, data in tqdm(enumerate(dataloader), total=num_batches):
            counter += 1
            with torch.cuda.device(self.config.device):
                input, target, vol_shape = data['input'], data['target_keypoints'].to(self.config.device, non_blocking=True), data['vol_shape']
                #target = data['gt_boxes']

                self.optimizer.zero_grad()
                with torch.amp.autocast(enabled=True, device_type='cuda'):     
                    input_hm, input_reg, target_hm, target_reg = self.model(input, vol_shape, target)
                    loss, hm_loss, reg_loss = self.criterion(input_hm, input_reg, target_hm, target_reg)
                
                #output, target_m = self.model(input, vol_shape, target) 
                #loss = self.criterion(output, target_m)
                    
                train_running_loss += loss.detach().item()
                hm_loss_tot += hm_loss.detach().item()
                reg_loss_tot += reg_loss.detach().item()
                
                gradnorm_loss = self.grad_norm([hm_loss, reg_loss], i)
                # 1) Backprop from lossA alone
                '''
                self.optimizer.zero_grad()
                hm_loss.backward(retain_graph=True)  # Keep the graph for second backward pass

                grad_norm_A = 0.0
                for p in self.model.parameters():
                    if p.grad is not None:
                        grad_norm_A += p.grad.data.norm(2).item() ** 2
                grad_norm_A = grad_norm_A ** 0.5
                print(f"Grad norm (lossA): {grad_norm_A:.4f}")

                # 2) Backprop from lossB alone
                self.optimizer.zero_grad()
                reg_loss.backward()

                grad_norm_B = 0.0
                for p in self.model.parameters():
                    if p.grad is not None:
                        grad_norm_B += p.grad.data.norm(2).item() ** 2
                grad_norm_B = grad_norm_B ** 0.5
                print(f"Grad norm (lossB): {grad_norm_B:.4f}")
                '''

                #loss.backward()
                #self.optimizer.step()
                scaler.scale(gradnorm_loss).backward()
                scaler.unscale_(self.optimizer)
                clip_grad_norm_(self.model.parameters(), 10)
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
        # calculate the number of batches
        num_batches = int(len(dataset)/dataloader.batch_size)
        with torch.no_grad():
            for i, data in tqdm(enumerate(dataloader), total=num_batches):
                counter += 1
                input, target, metrics_dict, vol_shape = data['input'], data['target_keypoints'].to(self.config.device), \
                                             data["metrics_dict"], data['vol_shape']

                outputs, pred_hm, pred_reg, target_hm, target_reg = self.model(input, vol_shape, target)
                #outputs, target = self.model(input, vol_shape, target)
                #outputs = outputs.F
                loss, hm_loss, reg_loss = self.criterion(pred_hm, pred_reg, target_hm, target_reg)
                #loss = self.criterion(outputs, target)
                valid_running_loss += loss.detach().item()
                hm_loss_tot += hm_loss.detach().item()
                reg_loss_tot += reg_loss.detach().item()

                if self.check_outputs:
                    #theta1_err, theta2_err = self.metrics_func(outputs, metrics_dict)
                    d_err, theta1_err, theta2_err = self.metrics_func(outputs, metrics_dict)
                    distances += d_err
                    #rx += rx_err
                    #ry += ry_err
                    #rz += rz_err
                    wrist_angles += theta1_err
                    finger_angles += theta2_err

        valid_loss = valid_running_loss/counter
        hm_loss_tot = hm_loss_tot/counter
        reg_loss_tot = reg_loss_tot/counter
        if self.check_outputs:
            return valid_loss, distances/counter, wrist_angles/counter, finger_angles/counter, hm_loss_tot, reg_loss_tot
        else:
            return valid_loss


    def train(self, train_loader, train_data, valid_loader, valid_data, savename):
        print('Initializing training...')
        if self.config.load_checkpoint is not None:
            checkpoint = torch.load(self.config.load_checkpoint )
            self.model.load_state_dict(checkpoint['model_state_dict'])
            self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
            epoch_start = checkpoint['epoch']
            self.criterion = checkpoint['loss']
        else:
            epoch_start = 0

        save_dir = os.path.join(os.path.join(self.config.checkpoint_dir, savename, self.config.date_time))
        if not os.path.exists(save_dir):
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
            #train_epoch_loss = self.__fit(train_loader, train_data)
            if self.check_outputs:
                val_epoch_loss, d_err, a1_err, a2_err, hm_loss_val, reg_loss_val = self.__validate(valid_loader, valid_data)
                distances.append(d_err)
                #rx.append(rx_err)
                #ry.append(ry_err)
                #rz.append(rz_err)
                wrist_angles.append(a1_err)
                finger_angles.append(a2_err)
                hm_losses.append(hm_loss_train)
                reg_losses.append(reg_loss_train)
            else:
                val_epoch_loss = self.__validate(valid_loader, valid_data)
            
            train_loss.append(train_epoch_loss)
            val_loss.append(val_epoch_loss)
            print(f"Train Loss: {train_epoch_loss:.12f}")
            print(f"HM Loss: {hm_loss_train:.12f}")
            print(f"Reg Loss: {reg_loss_train:.12f}")
            print(f'Val Loss: {val_epoch_loss:.12f}')
            if self.check_outputs:
                if self.wandb_run is not None:
                    self.wandb_run.log({
                        f"train/loss": train_epoch_loss,
                        f"train/hm_loss" : hm_loss_train,
                        f"train/reg_loss" : reg_loss_train,
                        f"val/loss": val_epoch_loss,
                        f"val/pos_error_mm": d_err,
                        f"val/theta1_avg_error": a1_err,
                        f"val/theta2_avg_error": a2_err,
                        f"val/hm_loss": hm_loss_val,
                        f"val/reg_loss": reg_loss_val
                    })
                print('Keypoint Distance Error:', d_err, 'mm')
                #print('Rx Error:', rx_err, 'degrees')
                #print('Ry Error:', ry_err, 'degrees')
                #rint('Rz Error:', rz_err, 'degrees')
                print('Theta1 Error:', a1_err, 'degrees')
                print('Theta2 Error:', a2_err, 'degrees')
            else:
                if self.wandb_run is not None:
                    self.wandb_run.log({
                        f"train/loss": train_epoch_loss,
                        f"val/loss": val_epoch_loss,
                    })

            if self.scheduler is not None:
                self.scheduler.step()
                print('Learning rate:', self.optimizer.param_groups[0]['lr'])

            if epoch % self.config.checkpoint_interval == 0:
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