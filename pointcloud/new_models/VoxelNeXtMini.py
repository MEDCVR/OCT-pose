import torch
import torch.nn as nn
import MinkowskiEngine as ME
from functools import partial
from pointcloud.new_models.minkowski import MinkUNet14


def post_act_block(in_channels, out_channels, kernel_size, stride=1, padding=0, conv_type='subm', norm_fn=None):
    """
    Implements a post-activation block using Minkowski Engine
    """
    if conv_type == 'subm':
        conv = ME.MinkowskiConvolution(in_channels, out_channels, kernel_size, stride=stride, dimension=3, bias=False)
    elif conv_type == 'spconv':
        conv = ME.MinkowskiConvolution(in_channels, out_channels, kernel_size, stride=stride, dimension=3, bias=False)
    elif conv_type == 'inverseconv':
        conv = ME.MinkowskiConvolutionTranspose(in_channels, out_channels, kernel_size, stride=stride, dimension=3, bias=False)
    else:
        raise NotImplementedError(f"conv_type {conv_type} not implemented")

    return nn.Sequential(
        conv,
        norm_fn(out_channels),
        ME.MinkowskiReLU()
    )


class SparseBasicBlock(ME.MinkowskiNetwork):
    """
    Implements a basic residual block using Minkowski Engine
    """
    def __init__(self, inplanes, planes, stride=1, norm_fn=None, downsample=None):
        ME.MinkowskiNetwork.__init__(self, D=3)
        self.conv1 = ME.MinkowskiConvolution(
            inplanes, planes, kernel_size=3, stride=stride, dimension=3, bias=False)
        self.bn1 = norm_fn(planes)
        self.relu = ME.MinkowskiReLU()
        self.conv2 = ME.MinkowskiConvolution(
            planes, planes, kernel_size=3, stride=stride, dimension=3, bias=False)
        self.bn2 = norm_fn(planes)
        self.downsample = downsample

    def forward(self, x):
        identity = x
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        out = self.conv2(out)
        out = self.bn2(out)

        if self.downsample is not None:
            identity = self.downsample(x)

        out = out + identity
        out = self.relu(out)
        return out


class VoxelResBackBone8xMinkowski(nn.Module):
    def __init__(self, input_channels, **kwargs):
        super().__init__()
        norm_fn = partial(ME.MinkowskiBatchNorm, eps=1e-3, momentum=0.01)

        spconv_kernel_sizes = [3, 3, 3, 3]
        channels = [16, 32, 64, 128, 128]
        out_channel = 128

        #self.sparse_shape = grid_size[::-1] + [1, 0, 0]

        self.conv_input = nn.Sequential(
            ME.MinkowskiConvolution(input_channels, channels[0], kernel_size=3, stride=1, dimension=3, bias=False),
            norm_fn(channels[0]),
            ME.MinkowskiReLU()
        )

        block = post_act_block

        self.conv1 = nn.Sequential(
            SparseBasicBlock(channels[0], channels[0], norm_fn=norm_fn),
            SparseBasicBlock(channels[0], channels[0], norm_fn=norm_fn),
        )

        self.conv2 = nn.Sequential(
            block(channels[0], channels[1], spconv_kernel_sizes[0], norm_fn=norm_fn, stride=2),
            SparseBasicBlock(channels[1], channels[1], norm_fn=norm_fn),
            SparseBasicBlock(channels[1], channels[1], norm_fn=norm_fn),
        )

        self.conv3 = nn.Sequential(
            block(channels[1], channels[2], spconv_kernel_sizes[1], norm_fn=norm_fn, stride=2),
            SparseBasicBlock(channels[2], channels[2], norm_fn=norm_fn),
            SparseBasicBlock(channels[2], channels[2], norm_fn=norm_fn),
        )

        self.conv4 = nn.Sequential(
            block(channels[2], channels[3], spconv_kernel_sizes[2], norm_fn=norm_fn, stride=2),
            SparseBasicBlock(channels[3], channels[3], norm_fn=norm_fn),
            SparseBasicBlock(channels[3], channels[3], norm_fn=norm_fn),
        )

        self.conv_out = nn.Sequential(
            ME.MinkowskiConvolution(channels[3], out_channel, kernel_size=3, stride=1, dimension=3, bias=False),
            norm_fn(out_channel),
            ME.MinkowskiReLU()
        )

        self.num_point_features = out_channel
        self.backbone_channels = {
            'x_conv1': channels[0],
            'x_conv2': channels[1],
            'x_conv3': channels[2],
            'x_conv4': channels[3]
        }

    def forward(self, input_sp_tensor):
        """
        Args:
            voxel_features: Tensor of shape (num_voxels, C)
            voxel_coords: Tensor of shape (num_voxels, 4), [batch_idx, z_idx, y_idx, x_idx]
            batch_size: int, number of batches
        Returns:
            encoded_spconv_tensor: Minkowski sparse tensor
        """

        x = self.conv_input(input_sp_tensor)
        x_conv1 = self.conv1(x)
        x_conv2 = self.conv2(x_conv1)
        x_conv3 = self.conv3(x_conv2)
        x_conv4 = self.conv4(x_conv3)
        out = self.conv_out(x_conv4)

        return out
    


class VoxelNeXtMini(nn.Module):

    def __init__(self, in_channels, num_keypoints, hm_radius=100):
        super().__init__()

        self.num_keypoints = num_keypoints

        self.backbone = VoxelResBackBone8xMinkowski(input_channels=in_channels)
        self.hm_head = MinkUNet14(in_channels=128, out_channels=num_keypoints)
        self.hm_radius = hm_radius

        self.curr_device = next(self.parameters()).device

        ### MLP Regression Heads
        self.MLP_reg_heads = []
        for i in range(num_keypoints):
            mlp = nn.Sequential(
                nn.Linear(128, 64, bias=True),
                nn.ReLU(), 
                nn.Linear(64, 3, bias=True)
            ).cuda()
            self.MLP_reg_heads.append(mlp)


    def __generate_sparse_3d_heatmaps(self, keypoints, points, r):
        """
        Generates a 3D heatmap for each keypoint based on proximity to points.

        Args:
            keypoints (np.ndarray): Array of keypoints of shape (K, 3).
            points (np.ndarray): Array of point coordinates of shape (N, 3).
            r (float): Radius parameter for the heatmap.

        Returns:
            np.ndarray: Heatmap of shape (N, K), where each column k is the heatmap for a keypoint.
        """
        
        N, K = points.shape[0], keypoints.shape[0]
        
        # Initialize the heatmap of shape (N, K)
        heatmap = torch.zeros((N, K)).to(self.curr_device)
        
        # Compute the heatmap for each keypoint
        for k in range(K):
            # Calculate the Euclidean distance from each point to the keypoint
            distances = torch.norm(points - keypoints[k], dim=1).to(self.curr_device)  # Shape: (N,)
            
            # Compute the heatmap values using the proximity function
            heatmap[:, k] = torch.maximum(torch.zeros(N).to(self.curr_device), 1 - distances / r)  # Apply the proximity function and threshold
        
        return heatmap
    
    def __convert_kps_to_featdim(self, keypoints, size_orig, size_lowdim):
        """Converts keypoint coordinates to lower-dim feature space"""
        ratio = torch.divide(size_lowdim, size_orig)

    def forward(self, x, targets=None):
          
        if self.training:
            # Update current device in use  
            self.curr_device = next(self.parameters()).device
            # Get original size
            #size_orig = torch.tensor([x.C[:, 1].max(), x.C[:, 2].max(), x.C[:, 3].max()], dtype=torch.int32).to(self.curr_device)
        
        x = self.backbone(x)

        if self.training:
            # Retrieve heatmap for lower-dim feature representation space
            assert targets is not None, "Please provide keypoints for heatmaps"
            keypoints = targets.reshape((-1, 3))
            #size_ds = torch.tensor([x.C[:, 1].max(), x.C[:, 2].max(), x.C[:, 3].max()], dtype=torch.int32).to(self.curr_device)
            #keypoints = self.__convert_kps_to_featdim(keypoints, size_orig, size_ds)
            hm_targets = self.__generate_sparse_3d_heatmaps(keypoints, x.C.detach().clone()[:, 1:], self.hm_radius)

        hm_est = self.hm_head(x)

        ###### Final processing layers
        # Make copy of heatmaps, which can be processed non-differentiably
        hm_copy = hm_est.F.detach().clone() 
        coords = hm_est.C.detach().clone()

        # Find maximum from each heatmap and regress respective keypoint
        keypoints_est = []
        for i in range(hm_copy.shape[1]):
            idx = torch.argmax(hm_copy[:, i])
            coord = coords[idx, :]

            query_point = torch.index_select(x.F, index=idx, dim=0)
            query_coord = torch.index_select(x.C, index=idx, dim=0)
            assert torch.eq(coord, query_coord).all() # Assert that the coordinates from HM and KP brach are the same
            keypoint = self.MLP_reg_heads[i](query_point)
            keypoints_est.append(keypoint)

        if self.training:
            return hm_est.F, torch.cat(keypoints_est, dim=1), hm_targets
        else:
            return torch.cat(keypoints_est, dim=1)
