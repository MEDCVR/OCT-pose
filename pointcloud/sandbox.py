# This script is used for trying out random stuff. Feel free to ignore
import torch
import numpy as np
import time
import torch.nn as nn
import json
from math import degrees
#from utils.util import ensure_keypoints_within_OCT_vol
#from new_models.loss_funcs import FocalMSELoss, WeightedMSELoss
#import new_models.mednextv1.create_mednext_v1 as mednext
#from new_models.Attention_UNet3D.attention_unet_3d import UNet3D
from mayavi import mlab

def visualize_point_cloud(coords: np.ndarray, keypoint_coordinates: np.ndarray = None, intensities : np.ndarray = None):
	mlab.figure(bgcolor=(0, 0, 0), size=(800, 600))
	N = intensities.shape[0]
	
	scalars = np.arange(N)
	x, y, z = coords.T
	if intensities is not None:
		#points = mlab.points3d(x, y, z, mode='point', scale_factor=1)
		points = mlab.points3d(x, y, z, mode='point', scale_factor=1)  # Use scalars to map colors

		# Assign colors directly as RGBA
		colors_with_alpha = np.hstack([intensities, np.ones((N, 1))])  # Add alpha channel
		lut = (colors_with_alpha * 255).astype(np.uint8)  # Convert to uint8 RGBA
		points.module_manager.scalar_lut_manager.lut.table = lut  # Assign lookup table (LUT)
	else:
		mlab.points3d(x, y, z, color=(0, 0, 1), mode='point', scale_factor=0.1)
    
	if keypoint_coordinates is not None:
		x_key, y_key, z_key = keypoint_coordinates.T
		mlab.points3d(x_key, y_key, z_key, color=(0, 1, 0), scale_factor=1, mode='sphere')
	mlab.show()

def soft_argmax(voxels):
	"""
	Arguments: voxel patch in shape (batch_size, channel, H, W, depth)
	Return: 3D coordinates in shape (batch_size, channel, 3)
	"""
	assert voxels.dim()==5
	# alpha is here to make the largest element really big, so it
	# would become very close to 1 after softmax
	alpha = 1000.0 
	N,C,H,W,D = voxels.shape
	soft_max = nn.functional.softmax(voxels.view(N,C,-1)*alpha,dim=2)
	soft_max = soft_max.view(voxels.shape)
	indices_kernel = torch.arange(start=0,end=H*W*D).unsqueeze(0)
	indices_kernel = indices_kernel.view((H,W,D))
	conv = soft_max*indices_kernel
	indices = conv.sum(2).sum(2).sum(2)
	z = indices%D
	y = (indices/D).floor()%W
	x = (((indices/D).floor())/W).floor()%H
	coords = torch.stack([x,y,z],dim=2)
	return coords


def generate_3d_heatmap(shape, keypoint, sigma):
    """
    Generate a 3D normalized Gaussian heatmap centered on a keypoint.

    Parameters:
    - shape: Tuple of 3 integers (x_dim, y_dim, z_dim), the dimensions of the 3D voxel volume.
    - keypoint: Tuple of 3 integers (x, y, z), the position of the keypoint in the voxel volume.
    - sigma: Float, the standard deviation of the Gaussian distribution.

    Returns:
    - heatmap: 3D numpy array of shape `shape`, the normalized probability distribution.
    """
    # Create 3D grid of indices
    x = np.arange(shape[0])
    y = np.arange(shape[1])
    z = np.arange(shape[2])
    x_grid, y_grid, z_grid = np.meshgrid(x, y, z, indexing="ij")
    
    # Calculate squared distances from the keypoint
    squared_distances = ((x_grid - keypoint[0]) ** 2 + 
                         (y_grid - keypoint[1]) ** 2 + 
                         (z_grid - keypoint[2]) ** 2)
    
    # Apply Gaussian function
    heatmap = np.exp(-squared_distances / (2 * sigma ** 2))
    
    # Normalize to make it a probability distribution
    heatmap /= np.sum(heatmap)
    
    return heatmap

def generate_3d_heatmaps(shape, keypoints, sigma=1):
	num_keypoints = keypoints.shape[0]
	h_shape = (1, num_keypoints) + shape
	h_shape = h_shape[1:]
	heatmaps = np.zeros(h_shape)
	for i in range(keypoints.shape[0]):
		heatmaps[i, :] = generate_3d_heatmap(shape, keypoints[i, :], sigma=sigma)
	return heatmaps

def closest_keypoints(C, K):
    """
    Computes the closest keypoint for each coordinate and generates a binary Nxk tensor.

    Args:
        C (torch.Tensor): Tensor of shape (N, 3) containing coordinates.
        K (torch.Tensor): Tensor of shape (k, 3) containing keypoints.

    Returns:
        torch.Tensor: Tensor of shape (N, 3) containing the closest keypoint for each coordinate.
        torch.Tensor: Tensor of shape (N, k), binary tensor where closest coordinate to each keypoint is marked with 1.
    """
    # Compute the pairwise squared distances between C and K
    dists = torch.cdist(C, K, p=2)  # Shape: (N, k)
    
    # Find the index of the closest keypoint for each coordinate
    closest_keypoint_indices = torch.argmin(dists, dim=1)  # Shape: (N,)

    # Create the output tensor of shape (N, 3) with the closest keypoint for each coordinate
    closest_keypoints = K[closest_keypoint_indices]  # Shape: (N, 3)

    # Create the binary tensor of shape (N, k)
    binary_closest = torch.zeros_like(dists, dtype=torch.int)  # Initialize with zeros
    binary_closest[torch.arange(C.shape[0]), closest_keypoint_indices] = 1

    # To mark the closest coordinate to each keypoint
    min_coord_indices = torch.argmin(dists, dim=0)  # Shape: (k,)
    binary_closest_by_keypoint = torch.zeros_like(dists, dtype=torch.int)
    binary_closest_by_keypoint[min_coord_indices, torch.arange(K.shape[0])] = 1

    return closest_keypoints, binary_closest_by_keypoint

#from pointcloud.new_models.minkowski import MinkUNetDual
#model = mednext.create_mednext_v1(num_input_channels=1, num_classes=6, model_id='S').cuda()
#import pcloud_util as pc_util
from easydict import EasyDict
import MinkowskiEngine as ME
from time import time
from new_models.minkowski import ResNet34, MinkUNet50, MinkUNet14
from copy import deepcopy
import pcloud_util as pc_util
from pointcloud.new_models.loss_funcs import WeightedMSELoss, FocalMSELoss, UNetDualLoss
from pointcloud.new_models.VoxelNeXtMini import VoxelResBackBone8xMinkowski, VoxelNeXtMini

vol_path = '/workspaces/pose/Data/pose-estimation/data/July 2/occlusion+ofv/1_preview.npy'
#vol_path = 'C:\\Users\\Micro Lab ML\\Desktop\\Erik\\OCT Project\\pose\\Data\\pose-estimation\\data\\July 2\\mirror\\1_preview.npy'
#label_path = 'C:\\Users\\Micro Lab ML\\Desktop\\Erik\\OCT Project\\pose\\Data\\pose-estimation\\labels_all\\July 2\\mirror\\1.json'
device = torch.device('cuda')

volume = np.load(vol_path) / 255
volume = volume.squeeze()
volume = np.transpose(volume, (0, 2, 1))
volume = np.flip(volume, axis=1)
volume = volume[:, ::4, ::6]
vol_shape_ds = volume.shape
volume = torch.tensor(volume.copy(), dtype=torch.float32).to(device)



model = ResNet34(in_channels=1, out_channels=6, add_dense_deconv=True).cuda()
model.train()
iters = 50
start = time()
#with torch.no_grad():
#	for i in range(iters):
vol = volume[:, ::4, ::6]
inp, coordinates = pc_util.voxel_to_METensorField(deepcopy(volume), torch.device('cuda'), threshold=0.55, add_batch_dim=True, sparseTensor=True)
#output = model(inp)
stop = time()


print('Time', (stop-start)/iters)
#print(output.shape)
#print(model)

#N = 2
#size = 20
#coords = torch.rand((N, 3))
#coords[:, 0] *= size
#coords[:, 1] *= size
#coords[:, 2] *= size
#coords = torch.cat([torch.zeros(N, 1), coords], dim=1)
#feats = torch.randn((N, 128))


#inp = ME.SparseTensor(coordinates=coords, features= feats, device=device)

keypoints = np.array([[5, 30, 48], 
					  [15, 10, 25],
					  [6, 31, 49]])

heatmap = pc_util.generate_3d_heatmap(keypoints, shape=(16, 80, 80), sigma=3)
loss= nn.MSELoss()

heatmap = torch.tensor(heatmap, dtype=torch.float32)
print(loss(heatmap[0], heatmap[1]))
print(loss(heatmap[0], heatmap[2]))
print(loss(heatmap[0], torch.zeros((16, 80, 80))))


'''
loss = UNetDualLoss()


#print(model)
import pcloud_util as pc_util
keypoints = np.array([[25, 100, 150],
						  [4, 40, 90],
						  [15, 150, 210],
						  [20, 210, 34],
						  [10, 54, 100],
						  [1, 156, 60]])

inp, coordinates = pc_util.voxel_to_METensorField(deepcopy(volume), torch.device('cuda'), threshold=0.55, add_batch_dim=True, sparseTensor=True)
coordinates = coordinates.detach().cpu().numpy()
heatmaps = pc_util.generate_sparse_3d_heatmaps(keypoints, coordinates, r=100)

heatmaps = torch.tensor(heatmaps, dtype=torch.float32)


torch.set_printoptions(precision=10, sci_mode=True)
loss = nn.MSELoss()
#loss = WeightedMSELoss(weight=(1, 1e3))
loss2 = FocalMSELoss(gamma=100)


print(loss(heatmaps[:, 0], heatmaps[:, 1]))
print(loss(heatmaps, torch.zeros(heatmaps.shape)))

print(loss2(heatmaps[:, 0], heatmaps[:, 1]))
print(loss2(heatmaps, torch.zeros(heatmaps.shape)))
'''
'''
volume = np.load(vol_path) / 255
volume = volume.squeeze()
volume = np.transpose(volume, (0, 2, 1))
volume = np.flip(volume, axis=1)
old_vol_shape = volume.shape

file = open(label_path)
data_json = json.load(file)
keypoints = np.array(data_json["keypoints"])
keypoints = keypoints / data_json["volume_size"] * old_vol_shape

keypoints = ensure_keypoints_within_OCT_vol(keypoints, old_vol_shape, stepsize=1)

# Transform keypoints and vol to visualize
volume = volume[:, ::21, ::35] #output (28, 55, 56)
vol_shape_pre_pad = volume.shape
x_pad = 14
y_pad = 1
z_pad = 0
volume = np.pad(volume, pad_width=((x_pad, x_pad), (y_pad, 0), (0, 0)))
sigma = 1
final_vol_shape = volume.shape

# Transform keypoints to match the new volumes shape
ratio = np.divide(vol_shape_pre_pad, old_vol_shape)
keypoints_out = keypoints * ratio[None, :] + np.ones((keypoints.shape[0], 3)) * np.array([x_pad, y_pad, z_pad])[None, :]

sigma = 3
shape = (64, 64, 64) #(64, 64, 64) 
#heatmaps = generate_3d_heatmaps(final_vol_shape, keypoints_out, sigma=sigma)
heatmaps = pc_util.generate_3d_heatmap(keypoints_out, shape, sigma=sigma)

#visualize_volume(volume, heatmaps=heatmaps)

#heatmaps = torch.tensor(heatmaps, dtype=torch.float32)
#heatmaps = heatmaps.unsqueeze(dim=0)
#keypoints_est = soft_argmax(heatmaps)
keypoints_est = np.zeros(keypoints_out.shape)
for i in range(keypoints_est.shape[0]):
	keypoints_est[i, :] = pc_util.heatmap_to_keypoints(heatmaps[i, :], num_keypoints=1, sigma=sigma)

print(keypoints_out)
print(keypoints_est)
print(keypoints_est - keypoints_out)

heatmaps = torch.tensor(heatmaps, dtype=torch.float32)
#loss = WeightedMSELoss(weight=torch.tensor([10, 1]))
loss = torch.nn.MSELoss()
#loss = FocalMSELoss(gamma=1)

print(loss(torch.zeros(shape), heatmaps[1]))
print(loss(torch.ones(shape)*heatmaps[1].mean(), heatmaps[1]))
print(loss(heatmaps[4], heatmaps[1]))
kps = np.array([[5, 5, 5],
				[7, 7, 7]])
hmaps = pc_util.generate_3d_heatmap(kps, shape, sigma=sigma)
hmaps = torch.tensor(hmaps, dtype=torch.float32)
print(loss(hmaps[0, :, :, :], hmaps[1, :, :, :]))

#hmap1 = torch.tensor(generate_3d_heatmap((56, 56, 56), (5, 5, 5), sigma=sigma), dtype=torch.float32)
#hmap2 = torch.tensor(generate_3d_heatmap((56, 56, 56), (6, 6, 6), sigma=sigma), dtype=torch.float32)
#print(loss(hmap1, hmap2))
print(heatmaps[0].sum())
'''




