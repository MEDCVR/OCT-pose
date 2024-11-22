# This script is used for trying out random stuff. Feel free to ignore
import torch
from pointcloud.new_models.pointnet2_sem_seg_msg import get_model as PointNet2Seg
from pointcloud.new_models.pointnet2_cls_msg import get_model as PointNet2Reg
import pointcloud.new_models.MedicalNetModified as MedNetMod
import pointcloud.new_models.MedicalNet as MedNet
import numpy as np
import time
import torch.nn as nn
import json
import pointcloud.pcloud_util as pc_util
from pointcloud.new_models.MedicalNetModified import resnet34
from math import degrees
from utils.vis_util import visualize_volume
from utils.util import ensure_keypoints_within_OCT_vol
from new_models.loss_funcs import FocalMSELoss, WeightedMSELoss
import new_models.mednextv1.create_mednext_v1 as mednext
from new_models.Attention_UNet3D.attention_unet_3d import UNet3D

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



vol_path = 'E:\\pose-estimation\\data\\July 5\\mirror+ofv\\1_preview.npy'
#'D:\\UofT\\code libs\\pose\\Data\\ISMR OCT Data - 28 Slices\\data\\bot_1\\set1_1_artprev.npy'
label_path = 'E:\\pose-estimation\\labels_all\\July 5\\mirror+ofv\\1.json'
#'D:\\UofT\\code libs\\pose\\Data\\ISMR OCT Data - 28 Slices\\labels_all\\bot_1\\set1_1.json'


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



#model = mednext.create_mednext_v1(num_input_channels=1, num_classes=6, model_id='S').cuda()
from new_models.Attention_UNet3D.attention_unet_3d import UNet3D
from torchsummary import summary

model = UNet3D(in_channels=1, out_channels=15).cuda()
model.eval()

tensor = torch.randn((1, 1, 64, 64, 64)).cuda()
#out_tensor = model(tensor)
tick = time.time()
#with torch.no_grad():
	#for i in range(20):
summary(model, (1, 64, 64, 64))
tock = time.time()

#print('Time', (tock-tick)/20)
#print(out_tensor.shape)
#print('Time:', (tock - tick)/10)

input_names = ["Input Volume"]
output_names = ["Output"]


#torch.onnx.export(model, tensor, "D:\\UofT\\code libs\\pose\\pointcloud\\saved_models\\3MT.onnx", input_names=input_names, output_names=output_names)