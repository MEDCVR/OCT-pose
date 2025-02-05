import spconv.pytorch as spconv
import torch
import torch.nn as nn
from functools import partial
from torch.nn.init import kaiming_normal_
import numpy as np
from pointcloud.new_models.VoxelNeXtMini2 import VoxelResBackBone8xVoxelNeXt, draw_gaussian_to_heatmap_voxels, find_points_within_range


class SeparateHead(nn.Module):
    def __init__(self, input_channels, sep_head_dict, kernel_size, init_bias=-2.19, use_bias=False):
        super().__init__()
        self.sep_head_dict = sep_head_dict

        for cur_name in self.sep_head_dict:
            output_channels = self.sep_head_dict[cur_name]['out_channels']
            num_conv = self.sep_head_dict[cur_name]['num_conv']

            fc_list = []
            for k in range(num_conv - 1): # Set back to SubMConv2D after!!
                #out_channels = int(input_channels//2)
                fc_list.append(spconv.SparseSequential(
                    spconv.SubMConv3d(input_channels, input_channels, kernel_size, padding=int(kernel_size//2), bias=use_bias, indice_key=cur_name),
                    nn.BatchNorm1d(input_channels),
                    nn.ReLU()
                ))
                #input_channels = out_channels
            fc_list.append(spconv.SubMConv3d(input_channels, output_channels, 1, bias=True, indice_key=cur_name+'out'))
            fc = nn.Sequential(*fc_list).cuda()
            if 'hm' in cur_name:
                fc[-1].bias.data.fill_(init_bias)
            else:
                for m in fc.modules():
                    if isinstance(m, spconv.SubMConv3d):
                        kaiming_normal_(m.weight.data)
                        if hasattr(m, "bias") and m.bias is not None:
                            nn.init.constant_(m.bias, 0)

            self.__setattr__(cur_name, fc)

    def set_train_mode(self, train_mode='heatmap'):
        
        freeze_name = 'reg' if train_mode == 'heatmap' else 'hm'
        for cur_name in self.sep_head_dict:
            if cur_name == freeze_name:
                for param in self.__getattr__(cur_name).parameters():
                    param.requires_grad = False

    def forward(self, x):
        ret_dict = {}
        for cur_name in self.sep_head_dict:
            ret_dict[cur_name] = self.__getattr__(cur_name)(x).features

        return ret_dict


class VoxelNeXtHead2(nn.Module):

    def __init__(self, num_keypoints, k=1):
        super().__init__()

        sep_head_dict = {
                'hm': {'out_channels': 1, 'num_conv': 2},
                'reg': {'out_channels': 3, 'num_conv': 4},
            }
        
        self.heads_list = nn.ModuleList()
        for i in range(num_keypoints):
            head = SeparateHead(256, sep_head_dict, kernel_size=3)
            self.heads_list.append(head)

        self.num_keypoints = num_keypoints
        self.k = k
        self.train_mode = 'regression'

    def set_train_mode(self, train_mode='heatmap'):
        for head in self.heads_list:
            head.set_train_mode(train_mode)

        self.train_mode = train_mode

    def assign_target_heatmaps(self, gt_keypoints, indices, spatial_shape, vol_shape_orig):
        # This function returns predictions and ground truth for keypoints and heatmaps respectively, 
        # in a tensor format
        m = indices.shape[0]
        target_hms = []
        gt_keypoints = gt_keypoints.squeeze()

        for i in range(self.num_keypoints):
            gt_keypoint = gt_keypoints[i]
            hm_target = gt_keypoints.new_zeros((m, 1))

            # Convert center (gt keypoint location) to voxel space
            center = gt_keypoint * torch.divide(spatial_shape, vol_shape_orig)
            distances = torch.norm(indices[:, 1:] - center, dim=1)
            closest_vox_idx = torch.argmin(distances, dim=0)
            # Generate the target heatmap
            hm_target = draw_gaussian_to_heatmap_voxels(hm_target, indices[:, 1:], indices[closest_vox_idx, 1:], 5)
            target_hms.append(hm_target)

        return torch.cat(target_hms, dim=1)
    
    def assign_target_heatmaps_sep(self, pred_dicts, gt_keypoints, indices, spatial_shape, vol_shape_orig):
        # This function returns predictions and ground truth for keypoints and heatmaps respectively, 
        # in a tensor format
        m = indices.shape[0]
        target_hms = []
        pred_hms = []
        gt_keypoints = gt_keypoints.squeeze()

        closest_vox_est_tot = torch.zeros(self.num_keypoints)
        for i in range(self.num_keypoints):
            pred_dict = pred_dicts[i]
            gt_keypoint = gt_keypoints[i]
            hm_target = gt_keypoints.new_zeros((m, 1))

            # Convert center (gt keypoint location) to voxel space
            center = gt_keypoint * torch.divide(spatial_shape, vol_shape_orig)
            distances = torch.norm(indices[:, 1:] - center, dim=1)
            closest_vox_idx = torch.argmin(distances, dim=0)
            # Generate the target heatmap
            hm_target = draw_gaussian_to_heatmap_voxels(hm_target, indices[:, 1:], indices[closest_vox_idx, 1:], 5)
            pred_hms.append(pred_dict['hm'])
            target_hms.append(hm_target)

            closest_vox_est = indices[pred_dict['hm'].squeeze().argmax(), 1:]
            closest_vox_est_tot[i] = (torch.abs(closest_vox_est - center)).mean()

        return torch.cat(pred_hms, dim=1), torch.cat(target_hms, dim=1), closest_vox_est_tot.mean()
    
    def assign_target_keypoints(self, pred_keypoints, pred_heatmap, gt_keypoints, indices, spatial_shape, vol_shape_orig):
        # This function returns predictions and ground truth for keypoints and heatmaps respectively, 
        # in a tensor format
        m = indices.shape[0]
        target_kps = []
        pred_kps = []

        gt_keypoints = gt_keypoints.squeeze()

        k = np.random.randint(1, 40)
        for i in range(self.num_keypoints):
            gt_keypoint = gt_keypoints[i]
            
            # Convert center (gt keypoint location) to voxel space
            center = gt_keypoint * torch.divide(spatial_shape, vol_shape_orig)
            
            # Generate the target regression (only select the closest voxel to the center)
            topk_indices = torch.topk(pred_heatmap[:, i], k, dim=0).indices
            topk_indices = topk_indices.squeeze()
            target_kp = center - indices[topk_indices, 1:]
            target_kps.append(target_kp)
            predictions = pred_keypoints[:, i*3:i*3+3]
            if k == 1:
                pred_kps.append(predictions[topk_indices].unsqueeze(0))
            else:
                pred_kps.append(predictions[topk_indices])

        return torch.cat(pred_kps, dim=0), torch.cat(target_kps, dim=0)
    
    def assign_target_keypoints_sep(self, pred_dicts, gt_keypoints, indices, spatial_shape, vol_shape_orig):
        # This function returns predictions and ground truth for keypoints and heatmaps respectively, 
        # in a tensor format
        target_kps = []
        pred_kps = []

        gt_keypoints = gt_keypoints.squeeze()

        k = np.random.randint(1, 40)
        for i in range(self.num_keypoints):
            pred_dict = pred_dicts[i]
            gt_keypoint = gt_keypoints[i]
            pred_heatmap = pred_dict['hm']
            # Convert center (gt keypoint location) to voxel space
            center = gt_keypoint * torch.divide(spatial_shape, vol_shape_orig)
            
            # Generate the target regression (only select the closest voxel to the center)
            topk_indices = torch.topk(pred_heatmap, k, dim=0).indices
            topk_indices = topk_indices.squeeze()
            target_kp = center - indices[topk_indices, 1:]
            target_kps.append(target_kp)
            predictions = pred_dict['reg']
            if k == 1:
                pred_kps.append(predictions[topk_indices].unsqueeze(0))
            else:
                pred_kps.append(predictions[topk_indices])

        return torch.cat(pred_kps, dim=0), torch.cat(target_kps, dim=0)
    
    def assign_target_keypoints_radius(self, pred_keypoints, pred_heatmap, gt_keypoints, indices, spatial_shape, vol_shape_orig):
        # This function returns predictions and ground truth for keypoints and heatmaps respectively, 
        # in a tensor format
        m = indices.shape[0]
        target_kps = []
        pred_kps = []

        gt_keypoints = gt_keypoints.squeeze()

        sample_range = torch.tensor([1.5, 13, 13]) # Find correct value for this later!! 
        for i in range(self.num_keypoints):
            gt_keypoint = gt_keypoints[i]
            
            # Convert center (gt keypoint location) to voxel space
            center = gt_keypoint * torch.divide(spatial_shape, vol_shape_orig)
            
            # Generate the target regression (only select the closest voxel to the center)
            topk_indices = find_points_within_range(indices[:, 1:], center, sample_range)
            topk_indices = topk_indices.squeeze()
            target_kp = center - indices[topk_indices, 1:]
            target_kps.append(target_kp)
            predictions = pred_keypoints[:, i*3:i*3+3]
            
            pred_kps.append(predictions[topk_indices])

        return torch.cat(pred_kps, dim=0), torch.cat(target_kps, dim=0)
    
    def generate_pred_keypoints(self, pred_dicts, indices, K=20):
        # Take the top 20 voxels and use weighted average
        keypoints = []
        for pred_dict in pred_dicts:
            hm = pred_dict['hm']
            reg = pred_dict['reg']

            # Get the top K voxels
            topk_indices = torch.topk(hm, K, dim=0).indices
            topk_reg = reg[topk_indices]
            topk_hm = hm[topk_indices]
            topk_idx = indices[topk_indices, 1:]

            # Compute the absolute keypoint coordinate
            topk_kp = topk_idx + topk_reg

            if K > 1:
                topk_hm = topk_hm.unsqueeze(1)

            # Compute the weighted average
            kp = torch.sum(topk_kp * topk_hm, dim=0) / torch.sum(topk_hm + 1e-6, dim=0) # Add 1e-6 to avoid division by zero
            keypoints.append(kp.unsqueeze(0))

        return torch.cat(keypoints)
    
    def convert_keypoints_to_orig_space(self, keypoints, spatial_shape, vol_shape_orig):
        return keypoints * torch.divide(vol_shape_orig, spatial_shape)[None, :]

    def forward(self, x, vol_shape_orig, gt_keypoints=None):

        pred_dicts = []
        for head in self.heads_list:
            pred = head(x)
            pred_dicts.append(pred)

        indices = x.indices
        spatial_shape = torch.tensor(x.spatial_shape, dtype=torch.int32).to(x.features.device)  

        if self.training:
            assert gt_keypoints is not None, "Ground truth keypoints must be provided for training" 
            if self.train_mode == 'heatmap':
                
                heatmap_pred, heatmap_target, _ = self.assign_target_heatmaps_sep(pred_dicts, gt_keypoints, indices, spatial_shape, vol_shape_orig)
                return heatmap_pred, heatmap_target
            else:
                keypoints_pred, keypoints_target = self.assign_target_keypoints_sep(pred_dicts, gt_keypoints, indices, spatial_shape, vol_shape_orig)
                return keypoints_pred, keypoints_target
        else:
            if self.train_mode == 'heatmap':
                heatmap_pred, heatmap_target, closest_vox_dist = self.assign_target_heatmaps_sep(pred_dicts, gt_keypoints, indices, spatial_shape, vol_shape_orig)
                return heatmap_pred, heatmap_target, closest_vox_dist
            else:
                
                keypoints_feat = self.generate_pred_keypoints(pred_dicts, indices, self.k)
                keypoints = self.convert_keypoints_to_orig_space(keypoints_feat, spatial_shape, vol_shape_orig)
            return keypoints, gt_keypoints
        

class VoxelNeXtMini3(nn.Module):

    def __init__(self, input_channels, num_keypoints, k=1):
        super().__init__()

        self.backbone = VoxelResBackBone8xVoxelNeXt(input_channels=input_channels).cuda()
        self.head = VoxelNeXtHead2(num_keypoints, k).cuda()

    def set_train_mode(self, train_mode='heatmap'):
        self.head.set_train_mode(train_mode)

        if not train_mode == 'heatmap':
            for param in self.backbone.parameters():
                param.requires_grad = False

    def forward(self, x, vol_shape, gt_keypoints=None):
        
        x = self.backbone(x)

        x = self.head(x, vol_shape, gt_keypoints)
        
        return x