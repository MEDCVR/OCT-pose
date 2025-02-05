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
    mask = torch.zeros(shape).cuda()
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
    def __init__(self, input_channels):
        super().__init__()
        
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

        out = self.bev_out(x_conv4)
        #out = x_conv4
        out = self.conv_out(out)
        out = self.shared_conv(out)

        return out, x_conv4.indices, x_conv4.spatial_shape
    

class SeparateHead(nn.Module):
    def __init__(self, input_channels, sep_head_dict, kernel_size, init_bias=-2.19, use_bias=False):
        super().__init__()
        self.sep_head_dict = sep_head_dict

        for cur_name in self.sep_head_dict:
            output_channels = self.sep_head_dict[cur_name]['out_channels']
            num_conv = self.sep_head_dict[cur_name]['num_conv']

            fc_list = []
            for k in range(num_conv - 1): # Set back to SubMConv2D after!!
                fc_list.append(spconv.SparseSequential(
                    spconv.SubMConv2d(input_channels, input_channels, kernel_size, padding=int(kernel_size//2), bias=use_bias, indice_key=cur_name),
                    nn.BatchNorm1d(input_channels),
                    nn.ReLU(),
                    #nn.Dropout(p=0.3) # Delete this after if need be
                ))
            fc_list.append(spconv.SubMConv2d(input_channels, output_channels, 1, bias=True, indice_key=cur_name+'out'))
            fc = nn.Sequential(*fc_list).cuda()
            if 'hm' in cur_name:
                fc[-1].bias.data.fill_(init_bias)
            else:
                for m in fc.modules():
                    if isinstance(m, spconv.SubMConv2d):
                        kaiming_normal_(m.weight.data)
                        if hasattr(m, "bias") and m.bias is not None:
                            nn.init.constant_(m.bias, 0)

            self.__setattr__(cur_name, fc)

    def forward(self, x):
        ret_dict = {}
        for cur_name in self.sep_head_dict:
            ret_dict[cur_name] = self.__getattr__(cur_name)(x).features

        return ret_dict



class VoxelNeXtHead(nn.Module):

    def __init__(self, num_keypoints, sep_head_dict=None, k=1, assign_all_kps_to_target=False):
        super().__init__()

        if sep_head_dict is None:
            sep_head_dict = {
                'hm': {'out_channels': num_keypoints, 'num_conv': 2},
                'reg': {'out_channels': 2*num_keypoints, 'num_conv': 2},
                'depth': {'out_channels': num_keypoints, 'num_conv': 2}
                #'hm': {'out_channels': 1, 'num_conv': 2},
                #'reg': {'out_channels': 3, 'num_conv': 4}
            }

        # Try working with seperate heads for each class for now, and see results
        #self.heads_list = nn.ModuleList()
        #for i in range(num_keypoints):
        #    head = SeparateHead(256, sep_head_dict, kernel_size=3)
        #    self.heads_list.append(head)
        self.head = SeparateHead(256, sep_head_dict, kernel_size=3)

        self.num_keypoints = num_keypoints
        self.k = k
        self.all_kps_target = assign_all_kps_to_target

        self.dropout = nn.Dropout(p=0.3)

    #def assign_target_batch(self, pred_dict, gt_keypoints, indices, spatial_shape, vol_shape_orig):
    #    
    #    batches = torch.unique(indices[:, 0])
    #    for _, batch in enumerate(batches):
    
    def assign_targets_with_bev(self, pred_dicts, gt_keypoints, indices, spatial_shape, vol_shape_orig):
        # This function returns predictions and ground truth for keypoints and heatmaps respectively, 
        # in a tensor format
        m = indices.shape[0]
        target_kps = []
        pred_kps = []
        target_hms = []
        pred_hms = []
        gt_keypoints = gt_keypoints.squeeze()
        
        head_regression = pred_dicts['reg']
        head_depth = pred_dicts['depth']
        head_heatmap = pred_dicts['hm']

        k = self.k #np.random.randint(1, 40)
        range_hm = torch.tensor([3, 3])
        for i in range(self.num_keypoints):
            gt_keypoint = gt_keypoints[i]
            hm_target = gt_keypoints.new_zeros((m, 1))
            center = gt_keypoint * torch.divide(spatial_shape, vol_shape_orig.squeeze())

            # Convert center (gt keypoint location) to voxel space
            center_yz = center[1:]
            center_x = center[0]
            distances = torch.norm(indices[:, 1:] - center_yz, dim=1)
            closest_vox_idx = torch.argmin(distances, dim=0)
            # Generate the target heatmap
            hm_idx = find_points_within_range2d(indices[:, 1:], center_yz, range_hm)
            hm_target[hm_idx] = 1
            hm_target = draw_gaussian_to_heatmap_voxels(hm_target, indices[:, 1:], indices[closest_vox_idx, 1:], 7)
            target_hms.append(hm_target)
            #pred_hms.append(pred_dict['hm'])
            
            # Generate the target regression (only select the closest voxel to the center)
            hm_pred_current = head_heatmap[:, i].squeeze()
            topk_indices = torch.topk(hm_pred_current, k, dim=0).indices #torch.topk(hm_target.squeeze(), k, dim=0).indices #find_points_within_range(indices[:, 1:], center, radius) #
            topk_indices = topk_indices.squeeze()

            # Get full predictions and respective targets
            predictions_yz = head_regression[:, i*2:i*2+2]
            predictions_x = head_depth[:, i]    
            targets_yz = center_yz - indices[:, 1:]
            targets_x = torch.ones(m).cuda() * center_x
            # Generate mask based on topk indices
            mask = create_mask(topk_indices, predictions_yz.shape)
            # Apply mask to predictions and targets
            target_yz = mask * targets_yz
            target_x = mask[:, 0] * targets_x
            predictions_yz = mask * predictions_yz
            predictions_x = mask[:, 0] * predictions_x
            target_kps.append(torch.cat([target_x.unsqueeze(1), target_yz], dim=1))
            pred_kps.append(torch.cat([predictions_x.unsqueeze(1), predictions_yz], dim=1))
            

        #return torch.cat(pred_hms, dim=1), torch.cat(pred_kps, dim=0), torch.cat(target_hms, dim=1), torch.cat(target_kps, dim=0)
        return pred_dicts['hm'], torch.cat(pred_kps, dim=1), torch.cat(target_hms, dim=1), torch.cat(target_kps, dim=1)

    def assign_targets(self, pred_dicts, gt_keypoints, indices, spatial_shape, vol_shape_orig):
        # This function returns predictions and ground truth for keypoints and heatmaps respectively, 
        # in a tensor format
        m = indices.shape[0]
        target_kps = []
        pred_kps = []
        target_hms = []
        pred_hms = []
        gt_keypoints = gt_keypoints.squeeze()
        
        head_regression = pred_dicts['reg']
        head_heatmap = pred_dicts['hm']

        k = self.k #np.random.randint(1, 40)
        range_hm = torch.tensor([1, 3, 3])
        for i in range(self.num_keypoints):
            gt_keypoint = gt_keypoints[i]
            hm_target = gt_keypoints.new_zeros((m, 1))

            # Convert center (gt keypoint location) to voxel space
            center = gt_keypoint * torch.divide(spatial_shape, vol_shape_orig)
            distances = torch.norm(indices[:, 1:] - center, dim=1)
            closest_vox_idx = torch.argmin(distances, dim=0)
            # Generate the target heatmap
            hm_idx = find_points_within_range(indices[:, 1:], center, range_hm)
            hm_target[hm_idx] = 1
            hm_target = draw_gaussian_to_heatmap_voxels(hm_target, indices[:, 1:], indices[closest_vox_idx, 1:], 7)
            target_hms.append(hm_target)
            #pred_hms.append(pred_dict['hm'])
            
            # Generate the target regression (only select the closest voxel to the center)
            hm_pred_current = head_heatmap[:, i].squeeze()
            topk_indices = torch.topk(hm_pred_current, k, dim=0).indices #torch.topk(hm_target.squeeze(), k, dim=0).indices #find_points_within_range(indices[:, 1:], center, radius) #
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
            

        #return torch.cat(pred_hms, dim=1), torch.cat(pred_kps, dim=0), torch.cat(target_hms, dim=1), torch.cat(target_kps, dim=0)
        return pred_dicts['hm'], torch.cat(pred_kps, dim=0), torch.cat(target_hms, dim=1), torch.cat(target_kps, dim=0)

    def generate_pred_keypoints(self, pred_dicts, indices, K=20):
        # Take the top 20 voxels and use weighted average
        keypoints = []
        heatmap = pred_dicts['hm']
        regression = pred_dicts['reg']
        for i in range(self.num_keypoints):
            hm = heatmap[:, i].squeeze()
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

        return torch.cat(keypoints)
    
    def generate_pred_keypoints_bev(self, pred_dict, indices, K=20):
        # Take the top 20 voxels and use weighted average
        keypoints = []
        heatmap = pred_dict['hm']
        regression_yz = pred_dict['reg']
        regression_x = pred_dict['depth']
        for i in range(self.num_keypoints):
            hm = heatmap[:, i].squeeze()
            yz = regression_yz[:, i*2:i*2+2]
            x = regression_x[:, i]

            # Get the top K voxels
            topk_indices = torch.topk(hm, K, dim=0).indices
            topk_yz = yz[topk_indices]
            topk_x = x[topk_indices]
            topk_reg = torch.cat([topk_x.unsqueeze(1), topk_yz], dim=1) # Concatenate x and yz dims
            topk_hm = hm[topk_indices]
            topk_idx = indices[topk_indices, 1:]
            topk_idx = torch.cat([torch.zeros(topk_idx.shape[0], 1).cuda(), topk_idx], dim=1)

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

    def forward(self, x, vol_shape_orig, indices_3d, spatial_shape, gt_keypoints=None):
        
        
        #pred_dicts = []
        #for head in self.heads_list:
        #    pred_dict = head(x)
        #    pred_dicts.append(pred_dict)
        #x = x.replace_feature(self.dropout(x.features))
        pred_dict = self.head(x)

        indices = x.indices
        spatial_shape = torch.tensor(spatial_shape, dtype=torch.int32).to(x.features.device)  
        if self.training:
            assert gt_keypoints is not None, "Ground truth keypoints must be provided for training" 
            pred_hm, pred_reg, target_hm, target_reg = self.assign_targets_with_bev(pred_dict, gt_keypoints, indices, spatial_shape, vol_shape_orig)
                                                                        #(pred_dicts, gt_keypoints, indices, spatial_shape, vol_shape_orig)
            
            return pred_hm, pred_reg, target_hm, target_reg
            
        else:
            keypoints_feat = self.generate_pred_keypoints_bev(pred_dict, indices, K=self.k)
            keypoints = self.convert_keypoints_to_orig_space(keypoints_feat, spatial_shape, vol_shape_orig)
            pred_hm, pred_reg, target_hm, target_reg = self.assign_targets_with_bev(pred_dict, gt_keypoints, indices, spatial_shape, vol_shape_orig)
            return keypoints, pred_hm, pred_reg, target_hm, target_reg


class VoxelNeXtMini2(nn.Module):

    def __init__(self, input_channels, num_keypoints, sep_head_dict=None, k=1, assign_all_kps_to_target=False):
        super().__init__()

        self.backbone = VoxelResBackBone8xVoxelNeXt(input_channels=input_channels).cuda()
        self.head = VoxelNeXtHead(num_keypoints, sep_head_dict, k, assign_all_kps_to_target).cuda()

    def forward(self, x, vol_shape, gt_keypoints=None):
        
        x, indices_3d, spatial_shape = self.backbone(x)

        x = self.head(x, vol_shape, indices_3d, spatial_shape, gt_keypoints)
        
        return x
    

class RegHead(nn.Module):
    def __init__(self, input_channels, kernel_size, use_bias):
        super().__init__()
        self.reg_head = spconv.SparseSequential(
                    spconv.SubMConv3d(input_channels, 128, kernel_size, padding=int(kernel_size//2), bias=use_bias, indice_key='reg'),
                    nn.BatchNorm1d(128),
                    nn.ReLU(),
                    spconv.SubMConv3d(128, 64, kernel_size, padding=int(kernel_size//2), bias=use_bias, indice_key='reg'),
                    nn.BatchNorm1d(64),
                    nn.ReLU(),
                    spconv.SubMConv3d(64, 32, kernel_size, padding=int(kernel_size//2), bias=use_bias, indice_key='reg'),
                    nn.BatchNorm1d(32),
                    nn.ReLU(),
                    spconv.SubMConv3d(32, 3, 1, bias=True, indice_key='reg'+'out')
        )
        for m in self.reg_head.modules():
            if isinstance(m, spconv.SubMConv3d):
                kaiming_normal_(m.weight.data)
                if hasattr(m, "bias") and m.bias is not None:
                    nn.init.constant_(m.bias, 0)

    def forward(self, x):
        return self.reg_head(x).features


def smooth_heatmap(indices, center, sigma=2):
    distance = torch.norm(indices - center, dim=1)
    heatmap = torch.exp(-distance**2 / (2 * sigma**2))


class VoxelNeXtHead2(nn.Module):

    def __init__(self, num_keypoints, k=1):
        super().__init__()

        input_channels = 256
        kernel_size = 3
        use_bias = False
        init_bias=-2.19
        self.hm_head = spconv.SparseSequential(
                    spconv.SubMConv3d(input_channels, input_channels, kernel_size, padding=int(kernel_size//2), bias=use_bias, indice_key='hm'),
                    nn.BatchNorm1d(input_channels),
                    nn.ReLU(),
                    spconv.SubMConv3d(input_channels, num_keypoints, 1, bias=True, indice_key='hm'+'out')
        )
        self.hm_head[-1].bias.data.fill_(init_bias)
        
        # self.reg_heads = nn.ModuleList()
        # for i in range(num_keypoints):
        #     reg_head = RegHead(256, kernel_size, use_bias)
        #     self.reg_heads.append(reg_head)

        self.reg_head = spconv.SparseSequential(
                    spconv.SubMConv3d(input_channels, 128, kernel_size, padding=int(kernel_size//2), bias=use_bias, indice_key='reg'),
                    nn.BatchNorm1d(128),
                    nn.ReLU(),
                    spconv.SubMConv3d(128, 64, kernel_size, padding=int(kernel_size//2), bias=use_bias, indice_key='reg'),
                    nn.BatchNorm1d(64),
                    nn.ReLU(),
                    spconv.SubMConv3d(64, 32, kernel_size, padding=int(kernel_size//2), bias=use_bias, indice_key='reg'),
                    nn.BatchNorm1d(32),
                    nn.ReLU(),
                    spconv.SubMConv3d(32, 3*num_keypoints, 3, bias=True, indice_key='reg'+'out')
        )
        for m in self.reg_head.modules():
            if isinstance(m, spconv.SubMConv3d):
                kaiming_normal_(m.weight.data)
                if hasattr(m, "bias") and m.bias is not None:
                    nn.init.constant_(m.bias, 0)

        self.num_keypoints = num_keypoints
        self.k = k
        self.train_mode = 'regression'

    def set_train_mode(self, train_mode='heatmap'):
        if train_mode == 'heatmap':
            for reg_head in self.reg_heads:
                for param in reg_head.parameters():
                    param.requires_grad = False
        else:
            for param in self.hm_head.parameters():
                param.requires_grad = False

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
            hm_target = draw_gaussian_to_heatmap_voxels(hm_target, indices[:, 1:], indices[closest_vox_idx, 1:], 15)
            target_hms.append(hm_target)

        return torch.cat(target_hms, dim=1)
    

    def assign_target_keypoints(self, pred_keypoints, pred_heatmap, gt_keypoints, indices, spatial_shape, vol_shape_orig):
        # This function returns predictions and ground truth for keypoints and heatmaps respectively, 
        # in a tensor format
        m = indices.shape[0]
        target_kps = []
        pred_kps = []

        gt_keypoints = gt_keypoints.squeeze()

        k = self.k #np.random.randint(1, 40)
        #radius = torch.tensor([1, 5, 5])
        for i in range(self.num_keypoints):
            gt_keypoint = gt_keypoints[i]
            
            # Convert center (gt keypoint location) to voxel space
            center = gt_keypoint * torch.divide(spatial_shape, vol_shape_orig)
            
            # Generate the target regression (only select the closest voxel to the center)
            topk_indices = torch.topk(pred_heatmap[:, i], k, dim=0).indices #find_points_within_range(indices[:, 1:], center, radius) #
            topk_indices = topk_indices.squeeze()

            # Get full predictions and respective targets
            predictions = pred_keypoints[:, i*3:i*3+3]
            targets = center - indices[:, 1:]
            # Generate mask based on topk indices
            mask = create_mask(topk_indices, predictions.shape)
            # Apply mask to predictions and targets
            target_kp = mask * targets
            predictions = mask * predictions
            target_kps.append(target_kp)
            pred_kps.append(predictions)
            
            #if k == 1:
            #    pred_kps.append(predictions[topk_indices].unsqueeze(0))
            #else:
            #    pred_kps.append(predictions[topk_indices])

        return torch.cat(pred_kps, dim=0), torch.cat(target_kps, dim=0)
    
    def generate_pred_keypoints(self, heatmap, regression, indices, K=20):
        # Take the top 20 voxels and use weighted average
        keypoints = []
        for i in range(self.num_keypoints):
            hm = heatmap[:, i].squeeze()
            reg = regression[:, i*3:i*3+3]
            #reg = regression[i]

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

    def closest_vox_metric(self, heatmap_est, gt_keypoints, indices, spatial_shape, vol_shape_orig):
        gt_keypoints = gt_keypoints * torch.divide(spatial_shape, vol_shape_orig)[None, :]
        gt_keypoints = gt_keypoints.squeeze()
        closest_vox_est_tot = 0
        for i in range(self.num_keypoints):
            center = gt_keypoints[i]
            closest_vox_est = indices[heatmap_est[:, i].squeeze().argmax(), 1:]
            closest_vox_est_tot += (torch.abs(closest_vox_est - center)).mean()
        return closest_vox_est_tot/self.num_keypoints

    def forward(self, x, vol_shape_orig, gt_keypoints=None):

        indices = x.indices
        spatial_shape = torch.tensor(x.spatial_shape, dtype=torch.int32).to(x.features.device)  
        if self.training:
            assert gt_keypoints is not None, "Ground truth keypoints must be provided for training" 
            if self.train_mode == 'heatmap':
                heatmap_pred = self.hm_head(x).features
                heatmap_target = self.assign_target_heatmaps(gt_keypoints, indices, spatial_shape, vol_shape_orig)
                return heatmap_pred, heatmap_target
            else:
                heatmap_pred = self.hm_head(x).features
                
                #reg_preds = []
                #for reg_head in self.reg_heads:
                #    reg_preds.append(reg_head(x))
                reg_preds = self.reg_head(x).features
                keypoints_pred, keypoints_target = self.assign_target_keypoints(reg_preds, heatmap_pred, gt_keypoints, indices, spatial_shape, vol_shape_orig) 
                return keypoints_pred, keypoints_target
        else:
            heatmap = self.hm_head(x).features
            if self.train_mode == 'heatmap':
                closest_vox_metr = self.closest_vox_metric(heatmap, gt_keypoints, indices, spatial_shape, vol_shape_orig)
                heatmap_target = self.assign_target_heatmaps(gt_keypoints, indices, spatial_shape, vol_shape_orig)
                return heatmap, heatmap_target, closest_vox_metr
            else:
                #reg_preds = []
                #for reg_head in self.reg_heads:
                #    reg_preds.append(reg_head(x))
                reg_preds = self.reg_head(x).features
                keypoints_feat = self.generate_pred_keypoints(heatmap, reg_preds, indices, K=self.k)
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