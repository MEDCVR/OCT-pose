# This script is used for trying out random stuff. Feel free to ignore
import torch
from pointcloud.new_models.pointnet2_sem_seg_msg import get_model as PointNet2Seg
import numpy as np

#test_tensor = torch.randn((16, 3, 13000)).to('cuda')
#model = PointNet2Seg(num_classes=4*6).to('cuda')

#test_output = model(test_tensor)
#print(test_output[0].shape)
#print(test_output[1].shape)

array = np.array([1, 2, 3, 4, 5, 6])
indicies = np.array([1, 4])
print(array[indicies])