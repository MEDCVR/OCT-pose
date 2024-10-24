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



vol_path = 'D:\\UofT\\code libs\\pose\\Data\\ISMR OCT Data - 28 Slices\\bot_2\\set5_3_artprev.npy'
#vol_path = 'C:\\Users\\Micro Lab ML\\Desktop\\Erik\\OCT Project\\pose\\Data\\ISMR Data - 28 slice\\bot_2\\set2_3_artprev.npy'
label_path = 'D:\\UofT\\code libs\\pose\\Data\\ISMR OCT Data - 28 Slices\\labels all\\bot_2\\set5_3.json'
#label_path = 'C:\\Users\\Micro Lab ML\\Desktop\\Erik\\OCT Project\\pose\\Data\\ISMR Data - 28 slice\\labels all\\bot_2\\set2_3.json'

volume = np.load(vol_path) / 255.0
if len(volume.shape) > 3:
    volume = volume.squeeze()
#volume = np.transpose(volume, (2, 0, 1))  # height, depth, width -> width, height, depth
# volume = np.transpose(volume[0], (0, 2, 1))  # for full-size volumes
volume = np.transpose(volume, (0, 2, 1))
volume = np.flip(volume, axis=1)

with open(label_path, "r") as f:
    data_json = json.load(f)
    keypoints = np.array(data_json["keypoints"])
    keypoints = keypoints / data_json["volume_size"] * volume.shape


old_vol_shape = volume.shape
volume = volume[:, ::11, ::18] #output (28, 105, 102)
volume = np.pad(volume, pad_width=((2, 2), (0, 0), (2, 2)))
vol_np = volume[:, :-1, :]
new_vol_shape = vol_np.shape
volume = np.expand_dims(vol_np, axis=0) # Add channel dim
volume = torch.tensor(volume, dtype=torch.float32).to('cuda')

# Output from mednet is [6, 8, 28, 26]
# Transform keypoints
ratio = np.divide(np.array([56, 56, 56]), old_vol_shape)
keypoints_out = keypoints * ratio[None, :]

# Create small offset to test loss value
keypoints_off = np.zeros((6, 3))
for i in range(6):
	keypoints_off[i, :] = keypoints_out[i, :] - np.array([0.5, 0.5, 0.5])
heatmap_off = pc_util.generate_3d_heatmap(keypoints_off, (56, 56, 56), sigma=2)


heatmap_gt = pc_util.generate_3d_heatmap(keypoints_out, (56, 56, 56), sigma=2)

'''
model_path = 'C:\\Users\\Micro Lab ML\\Desktop\\Erik\\OCT Project\\pose\\pointcloud\\saved_models\\MedicalNet-34 Mod Real_450.pth'
#'D:\\UofT\\code libs\\pose\\checkpoints\\Medical Net Mod Real_450.pth'
model = resnet34(sample_input_D=32, sample_input_H=104, sample_input_W=112, num_seg_classes=6).to('cuda')
checkpoint = torch.load(model_path)
model.load_state_dict(checkpoint['model_state_dict'])
model.cuda()
model.eval()

volume = volume.unsqueeze(dim=0)
heatmap_out = model(volume)

heatmap_out = heatmap_out.to('cpu')
keypoints_est = soft_argmax(heatmap_out)
heatmap_out = heatmap_out.detach().numpy()
print(heatmap_out.max())
heatmap_out = heatmap_out.squeeze()
visualize_volume(vol_np, heatmaps=heatmap_out)

print(keypoints_est)

print(keypoints_out)
'''
loss = torch.nn.MSELoss()

heatmap_gt = torch.tensor(heatmap_gt, dtype=torch.float32)
heatmap_off = torch.tensor(heatmap_off, dtype=torch.float32)
torch.set_printoptions(precision=7, sci_mode=False)
print(loss(heatmap_gt[0, :, :, :], heatmap_gt[1, :, :, :])) #
print(loss(heatmap_gt[:, :, :, :], torch.zeros((6, 56, 56, 56))))
print(loss(heatmap_gt, heatmap_off))

'''
raw_vol = np.zeros((28, 1152, 1936))
vol_ds = raw_vol[:, ::11, ::18]
vol_ds = np.pad(vol_ds, pad_width=((2, 2), (0, 0), (2, 2)))
vol_ds = vol_ds[:, :-1, :]
print(vol_ds.shape)


test_tensor = torch.randn((1, 1, 32, 104, 112)).to('cpu')
# For standard MedNet, the above tensor results in output of [6, 8, 26, 28]


#test_tensor = torch.randn((1, 3, 13000)).to('cuda:0')
#'sample_input_D', 'sample_input_H', 'sample_input_W', and 'num_seg_classes'
model = MedNet.resnet101(sample_input_D=28, sample_input_H=105, sample_input_W=102, num_seg_classes=6).to('cpu')
#model = PointNet2Seg(4*6, 3).to('cuda:0')
model.eval()

start = time.time()

test_output = model(test_tensor)
end = time.time()
print(test_output.shape) # output shape [1, 6, 8, 28, 26]


#array = np.array([1, 2, 3, 4, 5, 6])
#indicies = np.array([1, 4])
#print(array[indicies])
'''