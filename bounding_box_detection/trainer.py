import torch
from tqdm import tqdm
import matplotlib.pyplot as plt
import makepath
import numpy as np
from math import acos, degrees
from utils.labels_util import convert_box_params_to_mm

class Trainer():

    def __init__(self, config, model, optimizer, criterion, scheduler=None, check_metrics=True):
        self.config = config
        self.model = model
        self.optimizer = optimizer
        self.criterion = criterion
        self.scheduler = scheduler
        self.check_outputs = check_metrics

        size_vox_np = np.array(config.voxel_volume_shape)
        size_mm_np = np.array(config.physical_volume_shape)
        self.mm_per_vox = np.divide(size_mm_np, size_vox_np)

    def __fit(self, dataloader, data):
        print('Training')
        self.model.train()

        train_running_loss = 0.0
        counter = 0
        # calculate the number of batches
        num_batches = int(len(data)/dataloader.batch_size)
        for i, data in tqdm(enumerate(dataloader), total=num_batches):
            counter += 1
            with torch.cuda.device(self.config.device):
                image, target = data['volume'].to(self.config.device, non_blocking=True), data['target'].to(self.config.device, non_blocking=True)
                
                self.optimizer.zero_grad()
                outputs = self.model(image)               
                loss = self.criterion(outputs, target)
                train_running_loss += loss.item()

                loss.backward()
                self.optimizer.step()
            
        train_loss = train_running_loss/counter
        return train_loss

    def calc_angles_and_pos(self, outputs, target, theta1_gt, theta2_gt, mm2vox_ratio):
        # Detach stuff to numpy
        theta1_gt = theta1_gt.detach().cpu().numpy()
        theta2_gt = theta2_gt.detach().cpu().numpy()
        outputs = outputs.detach().cpu().numpy()
        target = target.detach().cpu().numpy()
        # Calculate estimated position and joint angles
        num_batches = outputs.shape[0]
        d_err = 0
        theta1_err = 0
        theta2_err = 0
        for i in range(num_batches):
            # Convert from voxels to mm
            outputs_mm = convert_box_params_to_mm(outputs[i, :], mm2vox_ratio)
            target_mm = convert_box_params_to_mm(target[i, :], mm2vox_ratio)
            d_err += np.linalg.norm(outputs_mm[:3] - target_mm[:3])
            r0 = outputs_mm[3:6] - outputs_mm[:3]
            r1 = outputs_mm[9:12] - outputs_mm[6:9]
            r2 = outputs_mm[15:18] - outputs_mm[12:15]
            theta1 = degrees(acos(np.dot(r0, r1)/(np.linalg.norm(r0)*np.linalg.norm(r1))))
            theta2 = degrees(acos(np.dot(r1, r2)/(np.linalg.norm(r1)*np.linalg.norm(r2))))
            if theta1 > 90:
                theta1 = 180 - theta1
            theta1_err += abs(theta1 - theta1_gt[i])
            theta2_err += abs(theta2 - theta2_gt[i])

        theta1_err = theta1_err/num_batches
        theta2_err = theta2_err/num_batches
        d_err = d_err/num_batches

        return d_err, theta1_err, theta2_err


    def __validate(self, dataloader, dataset, check_outputs=True):
        print('Validating')
        self.model.eval()

        valid_running_loss = 0.0
        distances = 0.0
        wrist_angles = 0.0
        finger_angles = 0.0
        counter = 0
        # calculate the number of batches
        num_batches = int(len(dataset)/dataloader.batch_size)
        with torch.no_grad():
            for i, data in tqdm(enumerate(dataloader), total=num_batches):
                counter += 1
                image, target = data['volume'].to(self.config.device), data['target'].to(self.config.device)

                outputs = self.model(image)
                
                loss = self.criterion(outputs, target)
                valid_running_loss += loss.item()

                if check_outputs:
                    d_err, theta1_err, theta2_err = self.calc_angles_and_pos(outputs, target, data['theta1'], data['theta2'], self.mm_per_vox)
                    distances += d_err
                    wrist_angles += theta1_err
                    finger_angles += theta2_err

        valid_loss = valid_running_loss/counter
        if check_outputs:
            return valid_loss, distances/counter, wrist_angles/counter, finger_angles/counter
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

        train_loss = []
        val_loss = []
        if self.check_outputs:
            distances = []
            wrist_angles = []
            finger_angles = []
        for epoch in range(epoch_start, self.config.epochs_num):
            print(f"Epoch {epoch+1} of {self.config.epochs_num}")
            
            train_epoch_loss = self.__fit(train_loader, train_data)
            if self.check_outputs:
                val_epoch_loss, d_err, a1_err, a2_err = self.__validate(valid_loader, valid_data)
                distances.append(d_err)
                wrist_angles.append(a1_err)
                finger_angles.append(a2_err)
            else:
                val_epoch_loss = self.__validate(valid_loader, valid_data, check_outputs=False)
            
            train_loss.append(train_epoch_loss)
            val_loss.append(val_epoch_loss)
            print(f"Train Loss: {train_epoch_loss:.12f}")
            print(f'Val Loss: {val_epoch_loss:.12f}')
            if self.check_outputs:
                print('Distance Error:', d_err, 'mm')
                print('Theta1 Error', a1_err, 'degrees')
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
                            }, self.config.checkpoint_dir + '/' + savename + '_' + str(epoch) + '.pth')
            
        
        # loss plots
        plt.figure(figsize=(10, 7))
        plt.plot(train_loss, color='orange', label='train loss')
        plt.plot(val_loss, color='red', label='validataion loss')
        plt.xlabel('Epochs')
        plt.ylabel('Loss')
        plt.legend()
        plt.savefig(f"{self.config.output_dir}/loss_{savename}.png")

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
            plt.savefig(f"{self.config.output_dir}/metrics_{savename}.png")

        plt.show()

        print('DONE TRAINING')