import torch
import spconv
import torch.nn as nn
import spconv.pytorch as spconv
from functools import partial

input_channels = 4
# Define minimal input
voxel_features = torch.rand((10, input_channels), dtype=torch.float32).cuda()
voxel_coords = torch.randint(0, 10, (10, 4), dtype=torch.int32).cuda()
voxel_coords[:, 0] = 0  # Set batch indices to 0 if batch_size is 1

batch_size = 1
sparse_shape = [10, 10, 10]  # Example sparse shape

# Define the convolutional layer
#norm_fn = lambda x: nn.BatchNorm1d(x)
norm_fn = partial(nn.BatchNorm1d, eps=1e-3, momentum=0.01)  
conv_input = spconv.SparseSequential(
    spconv.SubMConv3d(input_channels, 16, 3, padding=1, bias=False, indice_key='subm1'),
    norm_fn(16),
    nn.ReLU(),
).cuda()

# Create SparseConvTensor
input_sp_tensor = spconv.SparseConvTensor(
    features=voxel_features,
    indices=voxel_coords,
    spatial_shape=sparse_shape,
    batch_size=batch_size
)

# Pass through the convolutional layer
x = conv_input(input_sp_tensor)
print("Output tensor:", x)
