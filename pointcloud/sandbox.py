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



vol_path = 'C:\\Users\\Micro Lab ML\\Desktop\\Erik\\OCT Project\\ML Data for RaL paper\\June 18\\other_objects+occlusion+out_of_view\\3_preview.npy'
label_path = 'C:\\Users\\Micro Lab ML\\Desktop\\Erik\\OCT Project\\ML Data for RaL paper\\labels_all\\June 18\\other_objects+occlusion+out_of_view\\3.json'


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
volume = volume[:, ::11, ::18] #output (28, 105, 106)
volume = np.pad(volume, pad_width=((2, 2), (0, 0), (2, 2)))
volume = volume[:, :-1, :]
new_vol_shape = np.array(volume.shape)
ratio = np.divide(new_vol_shape, old_vol_shape)
keypoints_out = keypoints * ratio[None, :]

visualize_volume(volume, keypoints_out)