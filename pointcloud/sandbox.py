# This script is used for trying out random stuff. Feel free to ignore
import torch
from pointcloud.new_models.pointnet2_sem_seg_msg import get_model as PointNet2Seg
from pointcloud.new_models.pointnet2_cls_msg import get_model as PointNet2Reg
import pointcloud.new_models.MedicalNet as MedNet
import numpy as np
import time



test_tensor = torch.randn((1, 1, 28, 105, 102)).to('cuda:0')
#test_tensor = torch.randn((1, 3, 13000)).to('cuda:0')
#'sample_input_D', 'sample_input_H', 'sample_input_W', and 'num_seg_classes'
model = MedNet.resnet10(sample_input_D=28, sample_input_H=105, sample_input_W=102, num_seg_classes=6).to('cuda:0')
#model = PointNet2Seg(4*6, 3).to('cuda:0')
model.eval()

start = time.time()
for i in range(50):
    test_output = model(test_tensor)
end = time.time()
print(test_output.shape) # output shape [1, 6, 8, 28, 26]
print('Time taken:', (end - start)/50)

#array = np.array([1, 2, 3, 4, 5, 6])
#indicies = np.array([1, 4])
#print(array[indicies])