import torch
import torch.nn as nn
import MinkowskiEngine as ME
import spconv.pytorch as spconv
import time

def voxel_to_minkowksi(volume, device, threshold=0.5, add_batch_dim=False):
    """Note: this only works on Linux, revisit later"""
    
    volume -= torch.ones(volume.shape).to(device)*threshold
    volume = nn.ReLU().to(device)(volume)
    # Get the indices of occupied voxels (non-zero entries)
    occupied_indices = torch.argwhere(volume)  # Shape: (N, 3), where N is the number of occupied voxels
    if add_batch_dim:
        batch_indices = torch.zeros((occupied_indices.size(0), 1), dtype=torch.int32).to(device)  # Shape: (N, 1)\
        coordinates = torch.cat([batch_indices, occupied_indices.type(torch.int32)], dim=1)  # Shape: (N, 4)
    else:
        coordinates = occupied_indices.type(torch.int32)
    # Extract the voxel intensities using advanced indexing
    voxel_intensities = volume[occupied_indices[:, 0], occupied_indices[:, 1], occupied_indices[:, 2]] 
    # Add the voxel intensities back to get their original values, and expand dim 
    features = voxel_intensities.unsqueeze(dim=1) + torch.ones((voxel_intensities.shape[0], 1)).to(device) * threshold
    features = torch.cat([features, features, features], dim = 1)

    # Create the sp SparseTensor
    sp = ME.SparseTensor(features=features.contiguous(), coordinates=coordinates.contiguous(), device=device)

    # Concatenate batch indices with normalized coordinates
    embeddings = torch.cat([coordinates, features], dim=1)  # Shape: (N, 4)
    # Create the coords_sp SparseTensor
    coords_sp = ME.SparseTensor(features=embeddings, coordinate_map_key=sp.coordinate_map_key,
                                coordinate_manager=sp.coordinate_manager, device=device)

    return sp, coords_sp, coordinates.detach().cpu().numpy()


def voxel_to_METensorField(volume, device, threshold=0.5, add_batch_dim=False, sparseTensor=False):

    volume -= torch.ones(volume.shape).to(device)*threshold # Use threshold as way to get rid of low voxel intensities
    volume = nn.ReLU().to(device)(volume)
    # Get the indices of occupied voxels (non-zero entries)
    occupied_indices = torch.argwhere(volume)  # Shape: (N, 3), where N is the number of occupied voxels
    # Concatenate batch indices and occupied voxel coordinates
    if add_batch_dim:
        batch_indices = torch.zeros((occupied_indices.size(0), 1), dtype=torch.int32).to(device)  # Shape: (N, 1)\
        coordinates = torch.cat([batch_indices, occupied_indices.type(torch.int32)], dim=1)  # Shape: (N, 4)
    else:
        coordinates = occupied_indices.type(torch.int32)
    # Create features tensor (e.g., ones)
    occupied_indices = occupied_indices.long()
    # Extract the voxel intensities using advanced indexing
    voxel_intensities = volume[occupied_indices[:, 0], occupied_indices[:, 1], occupied_indices[:, 2]] 
    # Add the voxel intensities back to get their original values, and expand dim 
    features = voxel_intensities.unsqueeze(dim=1) + torch.ones((voxel_intensities.shape[0], 1)).to(device) * threshold
    
    if sparseTensor:
        return ME.SparseTensor(features.contiguous(), coordinates.contiguous(), device=device), occupied_indices
    else:
        return ME.TensorField(coordinates=coordinates.to(device).contiguous(), features=features.to(device).contiguous())


def voxel_to_spconv(volume, device, sparse_shape, batch_size, threshold=0.5, coord_scale=None):

    start = time.time()

    volume -= torch.ones(volume.shape).to(device)*threshold # Use threshold as way to get rid of low voxel intensities
    volume = nn.ReLU().to(device)(volume)
    # Get the indices of occupied voxels (non-zero entries)
    occupied_indices = torch.argwhere(volume)  # Shape: (N, 3), where N is the number of occupied voxels
    # Concatenate batch indices and occupied voxel coordinates

    # Create features tensor (e.g., ones)
    occupied_indices = occupied_indices.long()
    # Extract the voxel intensities using advanced indexing
    voxel_intensities = volume[occupied_indices[:, 0], occupied_indices[:, 1], occupied_indices[:, 2]] 
    # Add the voxel intensities back to get their original values, and expand dim 
    features = voxel_intensities.unsqueeze(dim=1) + torch.ones((voxel_intensities.shape[0], 1)).to(device) * threshold

    if coord_scale is not None:
        occupied_indices = occupied_indices * coord_scale[None, :]
        occupied_indices = torch.round(occupied_indices, decimals=0)
        occupied_indices.to(torch.int64)
        sparse_shape = torch.round(sparse_shape, decimals=0)
        
    batch_indices = torch.zeros((occupied_indices.size(0), 1), dtype=torch.int32).to(device)  # Shape: (N, 1)\
    coordinates = torch.cat([batch_indices, occupied_indices.type(torch.int32)], dim=1)  # Shape: (N, 4)
    
    end = time.time()

    print('PREPROC TIME:', end - start)
    
    return spconv.SparseConvTensor(
            features=features,
            indices=coordinates.int(),
            spatial_shape=sparse_shape.int(),
            batch_size=batch_size
        )