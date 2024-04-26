import torch
import models
from datasets.stl_keypoints_dataset_v2 import STLBoundingBoxDataset
from train import transform, uniform_split
from functools import partial
from config import BoxConfig as config
import time
'''
This file is for testing models. Since we don't have any test data yet, 
I'm currently just using it to check the inference time of different models. 
'''

# Load data
box_transform = partial(transform, config=config, is3DResNet=False)
dataset = STLBoundingBoxDataset(config.data_root, size=(55, 55, 55), resize_to_cube=False, transform=box_transform)

sample_vol = dataset[0]['volume']

sample_vol = sample_vol.unsqueeze(dim=0)

###### Time models

# ResNet-18 with Residual block
layers = models.get_resnet_layers('18')
resblock = models.ResidualBlock
model = models.ResNet3D(resblock, layers, num_classes=6*config.num_boxes)
model.to(config.device)
model.eval()

tick = time.time()
output = model(sample_vol)
tock = time.time()
print('Inference time, ResNet-18 with normal block:', tock-tick)

# ResNet-18 with Contracting block
layers = models.get_resnet_layers('18')
resblock = models.Contracting_Block
model = models.ResNet3D(resblock, layers, num_classes=6*config.num_boxes)
model.to(config.device)
model.eval()

tick = time.time()
output = model(sample_vol)
tock = time.time()
print('Inference time, ResNet-18 with contracting block:', tock-tick)

# ResNet-34 with Contracting block
layers = models.get_resnet_layers('34')
resblock = models.Contracting_Block
model = models.ResNet3D(resblock, layers, num_classes=6*config.num_boxes)
model.to(config.device)
model.eval()

tick = time.time()
output = model(sample_vol)
tock = time.time()
print('Inference time, ResNet-34 with contracting block:', tock-tick)