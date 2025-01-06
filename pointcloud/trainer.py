#import sys
#sys.path.append('/home/microlab/Erik/pose')
import torch
from tqdm import tqdm
import matplotlib.pyplot as plt
import numpy as np
import os
import torch.nn as nn

class Trainer():

    def __init__(self, config, model, optimizer, criterion, mm_per_vox, scheduler=None, metrics_func=None, wandb_run=None):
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

        #size_vox_np = np.array(config.voxel_volume_shape)
        #size_mm_np = np.array(config.physical_volume_shape)
        self.mm_per_vox = mm_per_vox

        self.val_criterion = nn.SmoothL1Loss(beta=0.05)

    def __fit(self, dataloader, data):
        print('Training')
        self.model.train()
        self.model.cuda()

        train_running_loss = 0.0
        counter = 0
        # calculate the number of batches
        num_batches = int(len(data)/dataloader.batch_size)
        for i, data in tqdm(enumerate(dataloader), total=num_batches):
            counter += 1
            with torch.cuda.device(self.config.device):
                input, target, vol_shape = data['input'], data['target_keypoints'].to(self.config.device, non_blocking=True), data['vol_shape']
                #target = data['gt_boxes']

                self.optimizer.zero_grad()
                #with torch.cuda.amp.autocast(enabled=True):
                input_hm, input_reg, target_hm, target_reg = self.model(input, vol_shape, target)               
                loss = self.criterion(input_hm, input_reg, target_hm, target_reg)
                train_running_loss += loss.item()

                loss.backward()
                self.optimizer.step()
            
        train_loss = train_running_loss/counter
        return train_loss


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
        # calculate the number of batches
        num_batches = int(len(dataset)/dataloader.batch_size)
        with torch.no_grad():
            for i, data in tqdm(enumerate(dataloader), total=num_batches):
                counter += 1
                input, target, metrics_dict, vol_shape = data['input'], data['target_keypoints'].to(self.config.device), \
                                             data["metrics_dict"], data['vol_shape']

                outputs = self.model(input, vol_shape)
                #outputs = outputs.F
                loss = self.val_criterion(outputs, target)
                valid_running_loss += loss.item()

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
        if self.check_outputs:
            return valid_loss, distances/counter, wrist_angles/counter, finger_angles/counter
        else:
            return valid_loss


    def train(self, train_loader, train_data, valid_loader, valid_data, savename):
        print('Initializing training...')
        if self.config.load_checkpoint is not None:
            checkpoint = torch.load(self.config.load_checkpoint )
            self.model.load_state_dict(checkpoint['model_state_dict'])
            #self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
            epoch_start = 0 # checkpoint['epoch']
            #self.criterion = checkpoint['loss']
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
        for epoch in range(epoch_start, self.config.epochs_num):
            print(f"Epoch {epoch+1} of {self.config.epochs_num}")
            
            
            train_epoch_loss = self.__fit(train_loader, train_data)
            if self.check_outputs:
                val_epoch_loss, d_err, a1_err, a2_err = self.__validate(valid_loader, valid_data)
                distances.append(d_err)
                #rx.append(rx_err)
                #ry.append(ry_err)
                #rz.append(rz_err)
                wrist_angles.append(a1_err)
                finger_angles.append(a2_err)
            else:
                val_epoch_loss = self.__validate(valid_loader, valid_data)
            
            train_loss.append(train_epoch_loss)
            val_loss.append(val_epoch_loss)
            print(f"Train Loss: {train_epoch_loss:.12f}")
            print(f'Val Loss: {val_epoch_loss:.12f}')
            if self.check_outputs:
                if self.wandb_run is not None:
                    self.wandb_run.log({
                        f"train/loss": train_epoch_loss,
                        f"val/loss": val_epoch_loss,
                        f"val/position_avg_dist_error": d_err,
                        f"val/theta1_avg_error": a1_err,
                        f"val/theta2_avg_error": a2_err,
                    })
                print('Keypoint Distance Error:', d_err, 'mm')
                #print('Rx Error:', rx_err, 'degrees')
                #print('Ry Error:', ry_err, 'degrees')
                #rint('Rz Error:', rz_err, 'degrees')
                print('Theta1 Error:', a1_err, 'degrees')
                print('Theta2 Error:', a2_err, 'degrees')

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