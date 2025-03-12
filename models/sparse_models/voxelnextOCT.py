import spconv.pytorch as spconv
import torch
import torch.nn as nn
from functools import partial
from torch.nn.init import kaiming_normal_
import numpy as np
def post_act_block(in_channels, out_channels, kernel_size, indice_key=None, stride=1, padding=0,
                   conv_type='subm', norm_fn=None):

    if conv_type == 'subm':
        conv = spconv.SubMConv3d(in_channels, out_channels, kernel_size, bias=False, indice_key=indice_key)
    elif conv_type == 'spconv':
        conv = spconv.SparseConv3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding,
                                   bias=False, indice_key=indice_key)
    elif conv_type == 'inverseconv':
        conv = spconv.SparseInverseConv3d(in_channels, out_channels, kernel_size, indice_key=indice_key, bias=False)
    else:
        raise NotImplementedError

    m = spconv.SparseSequential(
        conv,
        norm_fn(out_channels),
        nn.ReLU(),
    )

    return m

def replace_feature(out, new_features):
    if "replace_feature" in out.__dir__():
        # spconv 2.x behaviour
        return out.replace_feature(new_features)
    else:
        out.features = new_features
        return out
    
def create_mask(indices, shape):
    n, c = shape
    mask = indices.new_zeros(shape) #torch.zeros(shape).cuda()
    if len(indices.shape) == 0:
        mask[indices, :] = torch.ones(c)
    else:
        for i in range(indices.shape[0]):
            mask[indices[i], :] = torch.ones(c)
    return mask

def draw_gaussian_to_heatmap_voxels(heatmap, indices, center, radius):
    distances = ((indices - center.unsqueeze(0))**2).sum(-1)

    diameter = 2 * radius + 1
    sigma = diameter / 6
    masked_gaussian = torch.exp(- distances / (2 * sigma * sigma))

    heatmap = heatmap.squeeze()
    masked_gaussian = masked_gaussian.squeeze()
    torch.max(heatmap, masked_gaussian, out=heatmap)

    return heatmap.unsqueeze(1)

def smooth_heatmap(indices, center, sigma=2):
    distance = torch.norm(indices - center, dim=1)
    heatmap = torch.exp(-distance**2 / (2 * sigma**2))


def find_points_within_range(points : torch.tensor, center : torch.tensor, ranges : torch.tensor):
    """
    Find all points within a specified 3D range from a center point.

    Args:
        points (torch.Tensor): A tensor of shape (N, 3) representing the 3D points.
        center (torch.Tensor): A tensor of shape (3,) representing the center point.
        ranges (tuple): A tuple (rx, ry, rz) specifying the range in x, y, and z directions.

    Returns:
        torch.Tensor: Indices of the points within the specified range.
    """
    # Compute the absolute differences along each axis
    distances = torch.abs(points - center)

    # Check if the points are within the specified range for each axis
    within_range = (distances[:, 0] <= ranges[0]) & \
                   (distances[:, 1] <= ranges[1]) & \
                   (distances[:, 2] <= ranges[2])

    # Get the indices of points that satisfy the condition
    indices = torch.nonzero(within_range, as_tuple=True)[0]

    return indices

def find_points_within_range2d(points : torch.tensor, center : torch.tensor, ranges : torch.tensor):
    """
    Find all points within a specified 2D range from a center point.

    Args:
        points (torch.Tensor): A tensor of shape (N, 2) representing the 3D points.
        center (torch.Tensor): A tensor of shape (2,) representing the center point.
        ranges (tuple): A tuple (ry, rz) specifying the range in y, and z directions.

    Returns:
        torch.Tensor: Indices of the points within the specified range.
    """
    # Compute the absolute differences along each axis
    distances = torch.abs(points - center)

    # Check if the points are within the specified range for each axis
    within_range = (distances[:, 0] <= ranges[0]) & \
                   (distances[:, 1] <= ranges[1]) 

    # Get the indices of points that satisfy the condition
    indices = torch.nonzero(within_range, as_tuple=True)[0]

    return indices



class SparseBasicBlock(spconv.SparseModule):
    expansion = 1

    def __init__(self, inplanes, planes, stride=1, norm_fn=None, downsample=None, indice_key=None):
        super(SparseBasicBlock, self).__init__()

        assert norm_fn is not None
        bias = norm_fn is not None
        self.conv1 = spconv.SubMConv3d(
            inplanes, planes, kernel_size=3, stride=stride, padding=1, bias=bias, indice_key=indice_key
        )
        self.bn1 = norm_fn(planes)
        self.relu = nn.ReLU()
        self.conv2 = spconv.SubMConv3d(
            planes, planes, kernel_size=3, stride=stride, padding=1, bias=bias, indice_key=indice_key
        )
        self.bn2 = norm_fn(planes)
        self.downsample = downsample
        self.stride = stride

    def forward(self, x):
        identity = x

        out = self.conv1(x)
        out = replace_feature(out, self.bn1(out.features))
        out = replace_feature(out, self.relu(out.features))

        out = self.conv2(out)
        out = replace_feature(out, self.bn2(out.features))

        if self.downsample is not None:
            identity = self.downsample(x)

        out = replace_feature(out, out.features + identity.features)
        out = replace_feature(out, self.relu(out.features))

        return out


class VoxelResBackBone8xVoxelNeXt(nn.Module):
    def __init__(self, input_channels, use_bev):
        super().__init__()
        
        self.use_bev = use_bev

        norm_fn = partial(nn.BatchNorm1d, eps=1e-3, momentum=0.01)

        spconv_kernel_sizes = [5, 5, 3, 3] # model_cfg.get('SPCONV_KERNEL_SIZES', [3, 3, 3, 3])
        channels = [32, 64, 128, 256, 256] # model_cfg.get('CHANNELS', [16, 32, 64, 128, 128])
        out_channel = 256 # model_cfg.get('OUT_CHANNEL', 128)


        self.conv_input = spconv.SparseSequential(
            spconv.SubMConv3d(input_channels, channels[0], 3, padding=1, bias=False, indice_key='subm1'),
            norm_fn(channels[0]),
            nn.ReLU(),
        )
        block = post_act_block

        self.conv1 = spconv.SparseSequential(
            SparseBasicBlock(channels[0], channels[0], norm_fn=norm_fn, indice_key='res1'),
            SparseBasicBlock(channels[0], channels[0], norm_fn=norm_fn, indice_key='res1'),
        )

        self.conv2 = spconv.SparseSequential(
            # [1600, 1408, 41] <- [800, 704, 21]
            block(channels[0], channels[1], spconv_kernel_sizes[0], norm_fn=norm_fn, stride=2, padding=int(spconv_kernel_sizes[0]//2), indice_key='spconv2', conv_type='spconv'),
            SparseBasicBlock(channels[1], channels[1], norm_fn=norm_fn, indice_key='res2'),
            SparseBasicBlock(channels[1], channels[1], norm_fn=norm_fn, indice_key='res2'),
        )

        self.conv3 = spconv.SparseSequential(
            # [800, 704, 21] <- [400, 352, 11]
            block(channels[1], channels[2], spconv_kernel_sizes[1], norm_fn=norm_fn, stride=2, padding=int(spconv_kernel_sizes[1]//2), indice_key='spconv3', conv_type='spconv'),
            SparseBasicBlock(channels[2], channels[2], norm_fn=norm_fn, indice_key='res3'),
            SparseBasicBlock(channels[2], channels[2], norm_fn=norm_fn, indice_key='res3'),
        )

        self.conv4 = spconv.SparseSequential(
            # [400, 352, 11] <- [200, 176, 6]
            block(channels[2], channels[3], spconv_kernel_sizes[2], norm_fn=norm_fn, stride=2, padding=int(spconv_kernel_sizes[2]//2), indice_key='spconv4', conv_type='spconv'),
            SparseBasicBlock(channels[3], channels[3], norm_fn=norm_fn, indice_key='res4'),
            SparseBasicBlock(channels[3], channels[3], norm_fn=norm_fn, indice_key='res4'),
        )

        self.conv5 = spconv.SparseSequential(
            # [200, 176, 6] <- [100, 88, 3]
            block(channels[3], channels[4], spconv_kernel_sizes[3], norm_fn=norm_fn, stride=2, padding=int(spconv_kernel_sizes[3]//2), indice_key='spconv5', conv_type='spconv'),
            SparseBasicBlock(channels[4], channels[4], norm_fn=norm_fn, indice_key='res5'),
            SparseBasicBlock(channels[4], channels[4], norm_fn=norm_fn, indice_key='res5'),
        )
        
        self.conv6 = spconv.SparseSequential(
            # [200, 176, 6] <- [100, 88, 3]
            block(channels[4], channels[4], spconv_kernel_sizes[3], norm_fn=norm_fn, stride=2, padding=int(spconv_kernel_sizes[3]//2), indice_key='spconv6', conv_type='spconv'),
            SparseBasicBlock(channels[4], channels[4], norm_fn=norm_fn, indice_key='res6'),
            SparseBasicBlock(channels[4], channels[4], norm_fn=norm_fn, indice_key='res6'),
        )
        self.conv_out = spconv.SparseSequential(
            # [200, 150, 5] -> [200, 150, 2]
            spconv.SparseConv2d(channels[3], out_channel, 3, stride=1, padding=1, bias=False, indice_key='spconv_down2'),
            norm_fn(out_channel),
            nn.ReLU(),
        )

        self.shared_conv = spconv.SparseSequential(
            spconv.SubMConv2d(out_channel, out_channel, 3, stride=1, padding=1, bias=True),
            nn.BatchNorm1d(out_channel),
            nn.ReLU(True),
        )

        self.conv_out3d = spconv.SparseSequential(
            # [200, 150, 5] -> [200, 150, 2]
            spconv.SparseConv3d(channels[3], out_channel, 3, stride=1, padding=1, bias=False, indice_key='spconv_down2'),
            norm_fn(out_channel),
            nn.ReLU(),
        )

        self.shared_conv3d = spconv.SparseSequential(
            spconv.SubMConv3d(out_channel, out_channel, 3, stride=1, padding=1, bias=True),
            nn.BatchNorm1d(out_channel),
            nn.ReLU(True),
            #nn.Dropout(p=0.5),
        )

        self.forward_ret_dict = {}
        self.num_point_features = out_channel
        self.backbone_channels = {
            'x_conv1': channels[0],
            'x_conv2': channels[1],
            'x_conv3': channels[2],
            'x_conv4': channels[3]
        }

    def bev_out(self, x_conv):
        features_cat = x_conv.features
        indices_cat = x_conv.indices[:, [0, 2, 3]]
        spatial_shape = x_conv.spatial_shape[1:]

        indices_unique, _inv = torch.unique(indices_cat, dim=0, return_inverse=True)
        features_unique = features_cat.new_zeros((indices_unique.shape[0], features_cat.shape[1]))
        features_unique.index_add_(0, _inv, features_cat)

        x_out = spconv.SparseConvTensor(
            features=features_unique,
            indices=indices_unique,
            spatial_shape=spatial_shape,
            batch_size=x_conv.batch_size
        )
        return x_out

    def forward(self, input_sp_tensor):
        """
        Args:
            batch_dict:
                batch_size: int
                vfe_features: (num_voxels, C)
                voxel_coords: (num_voxels, 4), [batch_idx, z_idx, y_idx, x_idx]
        Returns:
            batch_dict:
                encoded_spconv_tensor: sparse tensor
        """
        
        x = self.conv_input(input_sp_tensor)

        x_conv1 = self.conv1(x)
        x_conv2 = self.conv2(x_conv1)
        x_conv3 = self.conv3(x_conv2)
        x_conv4 = self.conv4(x_conv3)
        x_conv5 = self.conv5(x_conv4)
        x_conv6 = self.conv6(x_conv5)

        x_conv5.indices[:, 1:] *= 2
        x_conv6.indices[:, 1:] *= 4
        x_conv4 = x_conv4.replace_feature(torch.cat([x_conv4.features, x_conv5.features, x_conv6.features]))
        x_conv4.indices = torch.cat([x_conv4.indices, x_conv5.indices, x_conv6.indices])

        if self.use_bev:
            out = self.bev_out(x_conv4)
            out = self.conv_out(out)
            out = self.shared_conv(out)
        else:
            out = self.conv_out3d(x_conv4)
            out = self.shared_conv3d(out)

        return out, x_conv4.spatial_shape
    

class SeparateHead(nn.Module):
    def __init__(self, input_channels, sep_head_dict, kernel_size, init_bias=-2.19, use_bias=False, dropout=None, is3D=True):
        super().__init__()
        self.sep_head_dict = sep_head_dict

        conv_layer = spconv.SubMConv3d if is3D else spconv.SubMConv2d
        for cur_name in self.sep_head_dict:
            output_channels = self.sep_head_dict[cur_name]['out_channels']
            num_conv = self.sep_head_dict[cur_name]['num_conv']

            fc_list = []
            for k in range(num_conv - 1): # Set back to SubMConv2D after!!
                fc_list.append(spconv.SparseSequential(
                    conv_layer(input_channels, input_channels, kernel_size, padding=int(kernel_size//2), bias=use_bias, indice_key=cur_name),
                    nn.BatchNorm1d(input_channels),
                    nn.ReLU(),
                ))
                if dropout is not None:
                    fc_list.append(nn.Dropout(dropout))
            fc_list.append(conv_layer(input_channels, output_channels, 1, bias=True, indice_key=cur_name+'out'))
            fc = nn.Sequential(*fc_list).cuda()
            if 'hm' in cur_name:
                fc[-1].bias.data.fill_(init_bias)
            else:
                for m in fc.modules():
                    if isinstance(m, conv_layer):
                        kaiming_normal_(m.weight.data)
                        if hasattr(m, "bias") and m.bias is not None:
                            nn.init.constant_(m.bias, 0)

            self.__setattr__(cur_name, fc)

    def forward(self, x):
        ret_dict = {}
        for cur_name in self.sep_head_dict:
            ret_dict[cur_name] = self.__getattr__(cur_name)(x).features

        return ret_dict
    

class GlobalHead(nn.Module):

    def __init__(self, input_channels, num_conv, kernel_size=3, use_bias=False, dropout=None, is3D=True):
        super().__init__()
        fc_list = []
        conv_layer = spconv.SubMConv3d if is3D else spconv.SubMConv2d
        for k in range(num_conv - 1): # Set back to SubMConv2D after!!
            fc_list.append(spconv.SparseSequential(
                conv_layer(input_channels, input_channels, kernel_size, padding=int(kernel_size//2), bias=use_bias),
                nn.BatchNorm1d(input_channels),
                nn.ReLU(),
            ))
            if dropout is not None:
                fc_list.append(nn.Dropout(dropout))
        output_channels = input_channels // 2
        fc_list.append(conv_layer(input_channels, output_channels, 1, bias=True))
        fc_list.append(spconv.SparseSequential(
            spconv.SparseGlobalMaxPool(),
            nn.Linear(output_channels, 3, bias=True)
        ))

        self.fc = nn.Sequential(*fc_list).cuda()

    def forward(self, x):
        return self.fc(x)


class VoxelNeXtHead(nn.Module):

    def __init__(self, num_keypoints, cfg, regress_rot):
        super().__init__()

        if cfg.use_bev:
            if regress_rot:
                print("[NOTICE] Regressing 3D rotations not possible in BEV mode, using euler keypoints instead")
                num_keypoints = num_keypoints + 2
                regress_rot = False
            sep_head_dict = {
                'hm': {'out_channels': num_keypoints, 'num_conv': cfg.hm_layers},
                'reg': {'out_channels': 2*num_keypoints, 'num_conv': cfg.reg_layers},
                'depth': {'out_channels': num_keypoints, 'num_conv': cfg.reg_layers}
            }
        else:
            sep_head_dict = {
                'hm': {'out_channels': num_keypoints, 'num_conv': cfg.hm_layers},
                'reg': {'out_channels': 3*num_keypoints, 'num_conv': cfg.reg_layers}
            }
            if regress_rot:
                sep_head_dict.update({'rot': {'out_channels': 3, 'num_conv': cfg.reg_layers}})
            #    self.rot_head = GlobalHead(256, num_conv=2, kernel_size=3, dropout=cfg.dropout, is3D=True)


        self.head = SeparateHead(256, sep_head_dict, kernel_size=3, dropout=cfg.dropout, is3D=not cfg.use_bev)

        self.num_keypoints = num_keypoints
        self.k = cfg.k
        self.use_bev = cfg.use_bev
        self.cfg = cfg
        self.regress_rot = regress_rot

        self.rot_k = 50

    def assign_targets(self, pred_dict, gt_keypoints, indices, spatial_shape, vol_shape_orig):
        
        heatmap_all = pred_dict['hm']
        reg_all = pred_dict['reg']
        if self.use_bev:
            depth_all = pred_dict['depth']
        if self.regress_rot:
           rot_all = pred_dict['rot']
        batches = torch.unique(indices[:, 0])
        heatmaps_pred = []
        heatmaps_target = []
        kp_pred = []
        kp_target = []
        for _, batch in enumerate(batches):
            vol_shape_orig_current = vol_shape_orig[batch]
            current_batch_idx = torch.where(indices[:, 0] == batch)[0]
            indices_current = indices[current_batch_idx]
            heatmap_current = heatmap_all[current_batch_idx]
            reg_current = reg_all[current_batch_idx]
            gt_keypoints_current = gt_keypoints[batch, :, :]

            if self.use_bev:
                depth_current = depth_all[current_batch_idx]
                pred_dict_current = {'hm': heatmap_current, 'reg': reg_current, 'depth': depth_current}
                pred_hm_curr, pred_kp_curr, tar_hm_curr, tar_kp_curr = self.assign_targets_single_batch_bev(pred_dict_current, gt_keypoints_current, indices_current,
                                                                                                            spatial_shape, vol_shape_orig_current)
            else:
                pred_dict_current = {'hm': heatmap_current, 'reg': reg_current}
                if self.regress_rot:
                    rot_current = rot_all[current_batch_idx]
                    pred_dict_current.update({'rot' : rot_current})
                pred_hm_curr, pred_kp_curr, tar_hm_curr, tar_kp_curr = self.assign_targets_single_batch(pred_dict_current, gt_keypoints_current, indices_current,
                                                                                                        spatial_shape, vol_shape_orig_current)
            
            # Add stuff to output lists
            heatmaps_pred.append(pred_hm_curr)
            kp_pred.append(pred_kp_curr)
            heatmaps_target.append(tar_hm_curr)
            kp_target.append(tar_kp_curr)
        
        return torch.cat(heatmaps_pred, dim=0), torch.cat(kp_pred, dim=0), torch.cat(heatmaps_target, dim=0), torch.cat(kp_target, dim=0)

    
    def assign_targets_single_batch_bev(self, pred_dicts, gt_keypoints, indices, spatial_shape, vol_shape_orig):
        # This function returns predictions and ground truth for keypoints and heatmaps respectively, 
        # in a tensor format
        m = indices.shape[0]
        target_kps = []
        pred_kps = []
        target_hms = []
        gt_keypoints = gt_keypoints.squeeze()
        
        head_regression = pred_dicts['reg']
        head_depth = pred_dicts['depth']

        for i in range(self.num_keypoints):
            gt_keypoint = gt_keypoints[i]
            hm_target = gt_keypoints.new_zeros((m, 1))
            center = gt_keypoint * torch.divide(spatial_shape, vol_shape_orig.squeeze())

            # Convert center (gt keypoint location) to voxel space
            center_yz = center[1:]
            center_x = center[0]
            distances = torch.norm(indices[:, 1:] - center_yz, dim=1)
            
            # Generate the target heatmap
            if self.cfg.use_kp_as_hm_center:
                hm_target = draw_gaussian_to_heatmap_voxels(hm_target, indices[:, 1:], center, self.cfg.gaussian_radius)
            else:
                closest_vox_idx = torch.argmin(distances, dim=0)
                hm_target = draw_gaussian_to_heatmap_voxels(hm_target, indices[:, 1:], indices[closest_vox_idx, 1:], self.cfg.gaussian_radius)
            target_hms.append(hm_target)
            
            # Generate the target regression (only select the closest voxel to the center)
            topk_indices = torch.topk(hm_target.squeeze(), self.k, dim=0).indices 
            topk_indices = topk_indices.squeeze()

            # Get full predictions and respective targets
            predictions_yz = head_regression[:, i*2:i*2+2]
            predictions_x = head_depth[:, i]    
            targets_yz = center_yz - indices[:, 1:]
            targets_x = gt_keypoints.new_ones(m) * center_x
            # Generate mask based on topk indices
            mask = create_mask(topk_indices, predictions_yz.shape)
            # Apply mask to predictions and targets
            target_yz = mask * targets_yz
            target_x = mask[:, 0] * targets_x
            predictions_yz = mask * predictions_yz
            predictions_x = mask[:, 0] * predictions_x
            target_kps.append(torch.cat([target_x.unsqueeze(1), target_yz], dim=1))
            pred_kps.append(torch.cat([predictions_x.unsqueeze(1), predictions_yz], dim=1))
            
        return pred_dicts['hm'], torch.cat(pred_kps, dim=1), torch.cat(target_hms, dim=1), torch.cat(target_kps, dim=1)

    def assign_targets_single_batch(self, pred_dicts, gt_keypoints, indices, spatial_shape, vol_shape_orig):
        # This function returns predictions and ground truth for keypoints and heatmaps respectively, 
        # in a tensor format
        m = indices.shape[0]
        target_kps = []
        pred_kps = []
        target_hms = []
        gt_keypoints = gt_keypoints.squeeze()

        head_regression = pred_dicts['reg']
        head_heatmap = pred_dicts['hm']
        #head_rot = pred_dicts['rot'] #temp

        k = self.k 
        for i in range(self.num_keypoints):
            gt_keypoint = gt_keypoints[i]
            hm_target = gt_keypoints.new_zeros((m, 1))

            # Convert center (gt keypoint location) to voxel space
            #if self.regress_rot and i==6:
            #    kp_mid_link = gt_keypoints[3, :] - gt_keypoints[2, :]
            #    center = kp_mid_link * torch.divide(spatial_shape, vol_shape_orig)
            #else:
            center = gt_keypoint * torch.divide(spatial_shape, vol_shape_orig)
            distances = torch.norm(indices[:, 1:] - center, dim=1)
            # Generate the target heatmap
            if self.cfg.use_kp_as_hm_center:
                hm_target = draw_gaussian_to_heatmap_voxels(hm_target, indices[:, 1:], center, self.cfg.gaussian_radius)
            else:
                closest_vox_idx = torch.argmin(distances, dim=0)
                hm_target = draw_gaussian_to_heatmap_voxels(hm_target, indices[:, 1:], indices[closest_vox_idx, 1:], self.cfg.gaussian_radius)
            target_hms.append(hm_target)
            
            #if self.regress_rot and i==6:
            #    topk_indices = torch.topk(hm_target, k, dim=0).indices
            #    topk_indices = topk_indices.squeeze()
            #    predictions = pred_dicts['rot']
            #    y_rotation = gt_keypoints[6, :] * torch.divide(spatial_shape, vol_shape_orig) # Transform to new feature dim space
            #    y_rotation = (y_rotation / torch.norm(y_rotation)) * 2 # Re-normalize
            #    targets = gt_keypoints.new_ones((m, 3)) * y_rotation[None, :]
            #else:
            # Generate the target regression (only select the closest voxel to the center)
            hm_pred_current = head_heatmap[:, i].squeeze()
            topk_indices = torch.topk(hm_pred_current, k, dim=0).indices
            topk_indices = topk_indices.squeeze()
            # Get full predictions and respective targets
            predictions = head_regression[:, i*3:i*3+3]
            targets = center - indices[:, 1:]
            # Generate mask based on topk indices
            mask = create_mask(topk_indices, predictions.shape)
            # Apply mask to predictions and targets
            target_kp = mask * targets
            predictions = mask * predictions
            target_kps.append(target_kp)
            pred_kps.append(predictions)

            if i == 2 and self.regress_rot:
                # Add rotation regression for keypoint 2 only
                topk_rot = torch.topk(hm_target, self.rot_k, dim=0).indices
                topk_rot = topk_rot.squeeze()
                rot_pred = pred_dicts['rot']
                y_rotation = gt_keypoints[6, :] * torch.divide(spatial_shape, vol_shape_orig) # Transform to new feature dim space
                y_rotation = (y_rotation / torch.norm(y_rotation)) * 2 # Re-normalize
                rot_target = gt_keypoints.new_ones((m, 3)) * y_rotation[None, :]
                mask = create_mask(topk_rot, predictions.shape)
                rot_pred = mask * rot_pred
                rot_target = mask * rot_target
        target_kps.append(rot_target)
        pred_kps.append(rot_pred)
        
        return pred_dicts['hm'], torch.cat(pred_kps, dim=1), torch.cat(target_hms, dim=1), torch.cat(target_kps, dim=1)


    def generate_pred_keypoints(self, pred_dict, indices, spatial_shape, vol_shape_orig):
        heatmap_all = pred_dict['hm']
        reg_all = pred_dict['reg']
        if self.use_bev:
            depth_all = pred_dict['depth']
        if self.regress_rot:
           rot_all = pred_dict['rot']
        batches = torch.unique(indices[:, 0])
        keypoints_out = []
        for _, batch in enumerate(batches):
            
            current_batch_idx = torch.where(indices[:, 0] == batch)[0]
            indices_current = indices[current_batch_idx]
            heatmap_current = heatmap_all[current_batch_idx]
            reg_current = reg_all[current_batch_idx]
            vol_shape_orig_current = vol_shape_orig[batch]
            if self.use_bev:
                depth_current = depth_all[current_batch_idx]
                pred_dict_current = {'hm': heatmap_current, 'reg': reg_current, 'depth': depth_current}
                keypoints_current = self.generate_pred_keypoints_single_batch_bev(pred_dict_current, indices_current, self.k)
                # Convert keypoints to mm space
                keypoints_current = self.convert_keypoints_to_orig_space(keypoints_current, spatial_shape, vol_shape_orig_current)
            else:
                pred_dict_current = {'hm': heatmap_current, 'reg': reg_current}
                if self.regress_rot:
                   rot_current = rot_all[current_batch_idx]
                   pred_dict_current.update({'rot' : rot_current})   
                keypoints_current = self.generate_pred_keypoints_single_batch(pred_dict_current, indices_current, self.k)
                # Convert keypoints to mm space
                keypoints_current = self.convert_keypoints_to_orig_space(keypoints_current, spatial_shape, vol_shape_orig_current)
            
            # Add stuff to output lists
            keypoints_out.append(keypoints_current.unsqueeze(0))
        
        return torch.cat(keypoints_out, dim=0)

    def generate_pred_keypoints_single_batch(self, pred_dicts, indices, K=20):
        # Take the top 20 voxels and use weighted average
        keypoints = []
        heatmap = pred_dicts['hm']
        regression = pred_dicts['reg']
        if self.regress_rot:
            rotation = pred_dicts['rot']
        for i in range(self.num_keypoints):
            hm = heatmap[:, i].squeeze()
            #if i == 6:
            #    topk_indices = torch.topk(hm, K, dim=0).indices
            #    topk_hm = hm[topk_indices]
            #    rot = rotation[topk_indices]
            #    topk_hm = topk_hm.unsqueeze(1)
            #    kp = torch.sum(rot * topk_hm, dim=0) / torch.sum(topk_hm + 1e-6, dim=0)
            #    keypoints.append(kp.unsqueeze(0))
            #else:
            reg = regression[:, i*3:i*3+3]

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

        
            if i == 2 and self.regress_rot:
                topk_indices = torch.topk(hm, 1, dim=0).indices
                topk_hm = hm[topk_indices]
                topk_rot = rotation[topk_indices]
                topk_hm = topk_hm.unsqueeze(1)
                rot = torch.sum(topk_rot * topk_hm, dim=0) / torch.sum(topk_hm + 1e-6, dim=0) 
        
        if self.regress_rot:
            keypoints.append(rot.unsqueeze(0))
        

        return torch.cat(keypoints)
    
    def generate_pred_keypoints_single_batch_bev(self, pred_dict, indices, K=20):
        # Take the top 20 voxels and use weighted average
        keypoints = []
        heatmap = pred_dict['hm']
        regression_yz = pred_dict['reg']
        regression_x = pred_dict['depth']
        for i in range(self.num_keypoints):
            hm = heatmap[:, i]
            hm = hm.squeeze()

            yz = regression_yz[:, i*2:i*2+2]
            x = regression_x[:, i]

            # Get the top K voxels
            topk_indices = torch.topk(hm, K, dim=0).indices
            topk_yz = yz[topk_indices]
            topk_x = x[topk_indices]
            topk_reg = torch.cat([topk_x.unsqueeze(1), topk_yz], dim=1) # Concatenate x and yz dims
            topk_hm = hm[topk_indices]
            topk_idx = indices[topk_indices, 1:]
            topk_idx = torch.cat([regression_x.new_zeros((topk_idx.shape[0], 1)), topk_idx], dim=1)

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

    def forward(self, x, vol_shape_orig, spatial_shape, gt_keypoints=None):

        pred_dict = self.head(x)

        # if self.regress_rot:
        #     rot_pred = self.rot_head(x)
        #     rot_target = gt_keypoints[:, 6, :]

        indices = x.indices
        spatial_shape = torch.tensor(spatial_shape, dtype=torch.int32).to(x.features.device)  
        if self.training:
            assert gt_keypoints is not None, "Ground truth keypoints must be provided for training" 
            pred_hm, pred_reg, target_hm, target_reg = self.assign_targets(pred_dict, gt_keypoints, indices, spatial_shape, vol_shape_orig)

            return pred_hm, pred_reg, target_hm, target_reg
            
        else:
            keypoints = self.generate_pred_keypoints(pred_dict, indices, spatial_shape, vol_shape_orig)
            # if self.regress_rot:
            #     keypoints = torch.cat([keypoints, rot_pred.unsqueeze(dim=1)], dim=1)
            if gt_keypoints is not None:
                pred_hm, pred_reg, target_hm, target_reg = self.assign_targets(pred_dict, gt_keypoints, indices, spatial_shape, vol_shape_orig)
                return keypoints, pred_hm, pred_reg, target_hm, target_reg
            else:
                return keypoints


class VoxelNeXtOCT(nn.Module):

    def __init__(self, input_channels, num_keypoints, model_config, regress_rot=False):
        super().__init__()

        self.backbone = VoxelResBackBone8xVoxelNeXt(input_channels=input_channels, use_bev=model_config.use_bev)
        self.head = VoxelNeXtHead(num_keypoints, model_config, regress_rot)

    def forward(self, x, vol_shape, gt_keypoints=None):

        assert len(vol_shape.shape) == 2, "Volume shape must be a 2D tensor, please unsqueeze if only single volume in batch"
        x, spatial_shape = self.backbone(x)
       
        x = self.head(x, vol_shape, spatial_shape, gt_keypoints)
    

        return x