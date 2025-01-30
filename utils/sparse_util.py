import numpy as np
import torch
#from spconv.pytorch.utils import PointToVoxel
from pointcloud.config import BaseConfig 
from collections import defaultdict
from multiprocessing import Pool
from numba import njit, prange
#import cupy as cp
import numpy as np
from scipy.spatial import KDTree
from scipy.ndimage import gaussian_filter, maximum_filter
import torch.nn as nn
#import MinkowskiEngine as ME # Uncomment this if not in docker container for Minkowski Engine
from math import acos

############## Voxel functions (for e.g. MedNet) ######################
def generate_3d_heatmap(keypoints, shape, sigma):
    """
    Generates a 3D heatmap representing probability densities of 3D keypoints.

    Parameters:
    - keypoints: numpy array of shape (N, 3), where N is the number of keypoints.
                 Each keypoint is specified by its (x, y, z) coordinates.
    - shape: tuple of ints (nx, ny, nz), specifying the shape of the heatmap.
    - sigma: float, standard deviation of the Gaussian distributions.

    Returns:
    - heatmap: numpy array of shape [num_keypoints, x, y, z], representing the summed probability densities.
    """
    num_keypoints = keypoints.shape[0]
    shape4d = (1, num_keypoints) + shape 
    shape4d = shape4d[1:]   
    heatmap = np.zeros(shape4d, dtype=np.float32)

    for i in range(num_keypoints):
        
        x0, y0, z0 = keypoints[i, :]

        # Determine the range of indices to consider (within 3 standard deviations)
        x_min = int(np.floor(max(x0 - 3 * sigma, 0)))
        x_max = int(np.ceil(min(x0 + 3 * sigma, shape[0] - 1)))
        y_min = int(np.floor(max(y0 - 3 * sigma, 0)))
        y_max = int(np.ceil(min(y0 + 3 * sigma, shape[1] - 1)))
        z_min = int(np.floor(max(z0 - 3 * sigma, 0)))
        z_max = int(np.ceil(min(z0 + 3 * sigma, shape[2] - 1)))

        # Create local grids
        x = np.arange(x_min, x_max + 1)
        y = np.arange(y_min, y_max + 1)
        z = np.arange(z_min, z_max + 1)
        xx, yy, zz = np.meshgrid(x, y, z, indexing='ij')

        # Compute the squared distances from the keypoint
        D2 = (xx - x0) ** 2 + (yy - y0) ** 2 + (zz - z0) ** 2

        # Compute the Gaussian values
        G = np.exp(-D2 / (2 * sigma ** 2))

        # Add the Gaussian to the heatmap
        heatmap[i, x_min:x_max + 1, y_min:y_max + 1, z_min:z_max + 1] += G

    return heatmap


def heatmap_to_keypoints(heatmap, num_keypoints=None, threshold=None, window_size=5, sigma=1.0):
    """
    Converts a 3D heatmap into keypoint coordinates using peak detection and softargmax.

    Parameters:
    - heatmap: numpy array of shape (nx, ny, nz), the 3D heatmap.
    - num_keypoints: int, optional. Number of keypoints to extract. If None, all peaks above the threshold are extracted.
    - threshold: float, optional. Minimum value to consider a peak. If None, a default threshold is used.
    - window_size: int, size of the window to consider around each peak for softargmax.
    - sigma: float, standard deviation used in the Gaussian filter for smoothing.

    Returns:
    - keypoints: numpy array of shape (n, 3), where n is the number of detected keypoints.
    """
    # Smooth the heatmap to reduce noise
    smoothed_heatmap = gaussian_filter(heatmap, sigma=sigma)
    
    # Find local maxima
    neighborhood_size = window_size
    max_filtered = maximum_filter(smoothed_heatmap, size=neighborhood_size)
    peaks = (smoothed_heatmap == max_filtered)
    
    # Apply threshold
    if threshold is None:
        threshold = np.max(smoothed_heatmap) * 0.1  # Default threshold at 10% of the max value
    peaks = peaks & (smoothed_heatmap >= threshold)
    
    # Get coordinates of peaks
    peak_indices = np.argwhere(peaks)
    peak_values = smoothed_heatmap[peaks]
    
    # Sort peaks by value in descending order
    sorted_indices = np.argsort(-peak_values)
    if num_keypoints is not None:
        sorted_indices = sorted_indices[:num_keypoints]
    
    selected_peaks = peak_indices[sorted_indices]
    
    # Apply softargmax around each peak
    keypoints = []
    for idx in selected_peaks:
        x0, y0, z0 = idx
        # Define local window around the peak
        x_min = max(x0 - window_size//2, 0)
        x_max = min(x0 + window_size//2 + 1, heatmap.shape[0])
        y_min = max(y0 - window_size//2, 0)
        y_max = min(y0 + window_size//2 + 1, heatmap.shape[1])
        z_min = max(z0 - window_size//2, 0)
        z_max = min(z0 + window_size//2 + 1, heatmap.shape[2])
        
        # Local coordinates
        x = np.arange(x_min, x_max)
        y = np.arange(y_min, y_max)
        z = np.arange(z_min, z_max)
        xx, yy, zz = np.meshgrid(x, y, z, indexing='ij')
        
        # Extract local heatmap
        local_heatmap = heatmap[x_min:x_max, y_min:y_max, z_min:z_max]
        local_heatmap = np.clip(local_heatmap, a_min=0, a_max=None)  # Ensure non-negative values
        
        # Compute weights
        weights = local_heatmap
        sum_weights = np.sum(weights)
        if sum_weights == 0:
            # Avoid division by zero by skipping this peak
            continue
        
        # Compute softargmax
        x_coord = np.sum(xx * weights) / sum_weights
        y_coord = np.sum(yy * weights) / sum_weights
        z_coord = np.sum(zz * weights) / sum_weights
        
        keypoints.append([x_coord, y_coord, z_coord])
    
    # Quick fix for when no peaks found, deal with this later
    if len(keypoints) == 0:
        keypoints = np.array([0, 0, 0])
    else:
        keypoints = np.array(keypoints)
    
    return keypoints

def heatmaps_to_keypoints(heatmaps, num_keypoints, sigma):
    if torch.is_tensor(heatmaps):
        heatmaps = heatmaps.detach().cpu().numpy()
    keypoints = np.zeros((num_keypoints, 3))
    for i in range(num_keypoints):
        keypoints[i, :] = heatmap_to_keypoints(heatmaps[i, :, :, :], num_keypoints=1, sigma=sigma)

    return keypoints 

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

def generate_3d_heatmap_norm(shape, keypoint, sigma):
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

def generate_3d_heatmaps_norm(shape, keypoints, sigma=1):
    '''
    Generates a one-hot encoded 3D heatmap that is also normalized. 
    '''

    num_keypoints = keypoints.shape[0]
    h_shape = (1, num_keypoints) + shape
    h_shape = h_shape[1:]
    heatmaps = np.zeros(h_shape)
    for i in range(keypoints.shape[0]):
        heatmaps[i, :] = generate_3d_heatmap_norm(shape, keypoints[i, :], sigma=sigma)
    return heatmaps





############## Swin3D Model Related funcs ##########################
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

import spconv.pytorch as spconv
def voxel_to_spconv(volume, device, sparse_shape, batch_size, threshold=0.5):

    volume -= torch.ones(volume.shape).to(device)*threshold # Use threshold as way to get rid of low voxel intensities
    volume = nn.ReLU().to(device)(volume)
    # Get the indices of occupied voxels (non-zero entries)
    occupied_indices = torch.argwhere(volume)  # Shape: (N, 3), where N is the number of occupied voxels
    # Concatenate batch indices and occupied voxel coordinates
    
    batch_indices = torch.zeros((occupied_indices.size(0), 1), dtype=torch.int32).to(device)  # Shape: (N, 1)\
    coordinates = torch.cat([batch_indices, occupied_indices.type(torch.int32)], dim=1)  # Shape: (N, 4)
    
    # Create features tensor (e.g., ones)
    occupied_indices = occupied_indices.long()
    # Extract the voxel intensities using advanced indexing
    voxel_intensities = volume[occupied_indices[:, 0], occupied_indices[:, 1], occupied_indices[:, 2]] 
    # Add the voxel intensities back to get their original values, and expand dim 
    features = voxel_intensities.unsqueeze(dim=1) + torch.ones((voxel_intensities.shape[0], 1)).to(device) * threshold
    
    return spconv.SparseConvTensor(
            features=features,
            indices=coordinates.int(),
            spatial_shape=sparse_shape,
            batch_size=batch_size
        )

def generate_sparse_3d_heatmaps(keypoints, points, r):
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
    heatmap = np.zeros((N, K))
    
    # Compute the heatmap for each keypoint
    for k in range(K):
        # Calculate the Euclidean distance from each point to the keypoint
        distances = np.linalg.norm(points - keypoints[k], axis=1)  # Shape: (N,)
        
        # Compute the heatmap values using the proximity function
        heatmap[:, k] = np.maximum(0, 1 - distances / r)  # Apply the proximity function and threshold
        
    return heatmap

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






############## PointCloud Heatmap functions ############################
def knn_with_ball_query(points, x, k, radius):
    """
    Finds the k-nearest neighbors of a point within a specified radius.

    Parameters:
    - points (np.ndarray): The point cloud as an array of shape (N, 3).
    - x (np.ndarray): The query point of shape (3,).
    - k (int): The number of nearest neighbors to find.
    - radius (float): The maximum distance for the ball query.

    Returns:
    - neighbors (np.ndarray): The coordinates of the k-nearest neighbors within the radius.
    - distances (np.ndarray): The distances to the k-nearest neighbors.
    - original_indices (np.ndarray): The indices of the k-nearest neighbors in the original points array.
    """
    # Create a KDTree for the point cloud
    tree = KDTree(points)
    
    # Find all points within the radius first (ball query)
    indices_within_radius = tree.query_ball_point(x, radius)
    
    # If there are fewer points than k within the radius, adjust k
    num_points_in_radius = len(indices_within_radius)
    if num_points_in_radius < k:
        k = num_points_in_radius
    
    if k == 0:
        # No neighbors found within the radius
        return np.array([]), np.array([]), np.array([])
    
    # Extract points within the radius
    points_within_radius = points[indices_within_radius]
    
    tree2 = KDTree(points_within_radius)
    # Perform KNN search within the radius-limited points
    distances, local_indices = tree2.query(x, k=k, distance_upper_bound=radius)
    
    # Filter out any invalid results where the distance exceeds the radius
    valid_indices = distances < np.inf
    distances = distances[valid_indices]
    local_indices = local_indices[valid_indices]
    
    # Convert local indices within the radius-limited points back to original indices
    original_indices = np.array(indices_within_radius)[local_indices]
    
    # Get the actual coordinates of the nearest neighbors within the ball query
    neighbors = points[original_indices]
    
    return neighbors, distances, original_indices


def calc_pcheatmaps(points, keypoints, k, r):
    '''Returns Nx4J heatmap intesities and vectors for each keypoints, where J is the number of keypoints'''
    num_keypoints = keypoints.shape[0]
    N = points.shape[0]

    heatmap_array = np.zeros((N, 4*num_keypoints))
    for j in range(num_keypoints):
        keypoint = keypoints[j, :]
        nearest_points, distances, indicies = knn_with_ball_query(points, keypoint, k, r)
        num_nearest_points = nearest_points.shape[0]
        assert num_nearest_points > 5, "Not enough nearest points found. Increase k!"
        for n in range(num_nearest_points):
            nearest_point = nearest_points[n, :]
            distance = distances[n]
            intensity = 1 - distance/r 
            vector = (keypoint - nearest_point)/distance
            index = indicies[n]
            
            heatmap_array[index, j] = intensity
            heatmap_array[index, num_keypoints+3*j:num_keypoints+3*j+3] = vector

    return heatmap_array


def get_keypoints_from_pcheatmap(points, heatmap, num_keypoints, M, r):
    '''Return as set of J keypoints from the heatmap array in the format
    Assumes heatmap is a Nx4J numpy array. 
    '''

    keypoints = np.zeros((num_keypoints, 3))
    H = heatmap[:, :num_keypoints]
    U = heatmap[:, num_keypoints:]

    for j in range(num_keypoints):
        Hj = H[:, j]
        
        largest_indicies = np.argsort(Hj)[-M:]
        sum_w = np.sum(Hj[largest_indicies])
        keypoint = np.zeros(3)
        for i in largest_indicies:
            V = r * (1 - Hj[i])*U[i, 3*j:3*j+3]
            keypoint += Hj[i]*(V + points[i, :])/sum_w

        keypoints[j, :] = keypoint

    return keypoints




def transform_bounding_boxes(bboxes: np.ndarray, old_shape: tuple, new_shape: tuple):
    """
    Transforms bounding boxes to match the new voxel volume shape.
    
    Parameters:
    - bboxes: list of bounding boxes, each defined as [x, y, z, dx, dy, dz, rx, ry, rz]
    - old_shape: tuple, shape of the old voxel volume (old_x, old_y, old_z)
    - new_shape: tuple, shape of the new voxel volume (new_x, new_y, new_z)
    
    Returns:
    - transformed_bboxes: list of transformed bounding boxes
    """
    # Compute scaling factors
    scale_x = new_shape[0] / old_shape[0]
    scale_y = new_shape[1] / old_shape[1]
    scale_z = new_shape[2] / old_shape[2]

    transformed_bboxes = []
    
    for i in range(bboxes.shape[0]):
        x, y, z, dx, dy, dz, rx, ry, rz = bboxes[i, :]
        
        # Scale position
        new_x = x * scale_x
        new_y = y * scale_y
        new_z = z * scale_z
        
        # Scale dimensions
        new_dx = dx * scale_x
        new_dy = dy * scale_y
        new_dz = dz * scale_z
        
        # Orientation (rx, ry, rz) typically represents rotation angles and does not need to be scaled
        
        # Create transformed bounding box
        transformed_bbox = [new_x, new_y, new_z, new_dx, new_dy, new_dz, rx, ry, rz]
        transformed_bboxes.append(transformed_bbox)
    
    return np.array(transformed_bboxes)



def get_pad_params(desired_size, cur_size):
    """
    Get padding parameters for np.pad function
    Args:
        desired_size: int, Desired padded output size
        cur_size: int, Current size. Should always be less than or equal to cur_size
    Returns:
        pad_params: tuple(int), Number of values padded to the edges (before, after)
    """
    assert desired_size >= cur_size

    # Calculate amount to pad
    diff = desired_size - cur_size
    pad_params = (0, diff)

    return pad_params

@staticmethod
def collate_batch(batch_list, _unused=False):
    data_dict = defaultdict(list)
    for cur_sample in batch_list:
        for key, val in cur_sample.items():
            data_dict[key].append(val)
    batch_size = len(batch_list)
    ret = {}
    batch_size_ratio = 1

    for key, val in data_dict.items():
        try:
            if key in ['voxels', 'voxel_num_points']:
                if isinstance(val[0], list):
                    batch_size_ratio = len(val[0])
                    val = [i for item in val for i in item]
                ret[key] = np.concatenate(val, axis=0)
            elif key in ['points', 'voxel_coords']:
                coors = []
                if isinstance(val[0], list):
                    val =  [i for item in val for i in item]
                for i, coor in enumerate(val):
                    coor_pad = np.pad(coor, ((0, 0), (1, 0)), mode='constant', constant_values=i)
                    coors.append(coor_pad)
                ret[key] = np.concatenate(coors, axis=0)
            elif key in ['gt_boxes']:
                max_gt = max([len(x) for x in val])
                batch_gt_boxes3d = np.zeros((batch_size, max_gt, val[0].shape[-1]), dtype=np.float32)
                for k in range(batch_size):
                    batch_gt_boxes3d[k, :val[k].__len__(), :] = val[k]
                ret[key] = batch_gt_boxes3d

            elif key in ['roi_boxes']:
                max_gt = max([x.shape[1] for x in val])
                batch_gt_boxes3d = np.zeros((batch_size, val[0].shape[0], max_gt, val[0].shape[-1]), dtype=np.float32)
                for k in range(batch_size):
                    batch_gt_boxes3d[k,:, :val[k].shape[1], :] = val[k]
                ret[key] = batch_gt_boxes3d

            elif key in ['roi_scores', 'roi_labels']:
                max_gt = max([x.shape[1] for x in val])
                batch_gt_boxes3d = np.zeros((batch_size, val[0].shape[0], max_gt), dtype=np.float32)
                for k in range(batch_size):
                    batch_gt_boxes3d[k,:, :val[k].shape[1]] = val[k]
                ret[key] = batch_gt_boxes3d

            elif key in ['gt_boxes2d']:
                max_boxes = 0
                max_boxes = max([len(x) for x in val])
                batch_boxes2d = np.zeros((batch_size, max_boxes, val[0].shape[-1]), dtype=np.float32)
                for k in range(batch_size):
                    if val[k].size > 0:
                        batch_boxes2d[k, :val[k].__len__(), :] = val[k]
                ret[key] = batch_boxes2d
            elif key in ["images", "depth_maps"]:
                # Get largest image size (H, W)
                max_h = 0
                max_w = 0
                for image in val:
                    max_h = max(max_h, image.shape[0])
                    max_w = max(max_w, image.shape[1])

                # Change size of images
                images = []
                for image in val:
                    pad_h = get_pad_params(desired_size=max_h, cur_size=image.shape[0])
                    pad_w = get_pad_params(desired_size=max_w, cur_size=image.shape[1])
                    pad_width = (pad_h, pad_w)
                    pad_value = 0

                    if key == "images":
                        pad_width = (pad_h, pad_w, (0, 0))
                    elif key == "depth_maps":
                        pad_width = (pad_h, pad_w)

                    image_pad = np.pad(image,
                                        pad_width=pad_width,
                                        mode='constant',
                                        constant_values=pad_value)

                    images.append(image_pad)
                ret[key] = np.stack(images, axis=0)
            elif key in ['calib']:
                ret[key] = val
            elif key in ["points_2d"]:
                max_len = max([len(_val) for _val in val])
                pad_value = 0
                points = []
                for _points in val:
                    pad_width = ((0, max_len-len(_points)), (0,0))
                    points_pad = np.pad(_points,
                            pad_width=pad_width,
                            mode='constant',
                            constant_values=pad_value)
                    points.append(points_pad)
                ret[key] = np.stack(points, axis=0)
            elif key in ['camera_imgs']:
                ret[key] = torch.stack([torch.stack(imgs,dim=0) for imgs in val],dim=0)
            else:
                ret[key] = np.stack(val, axis=0)
        except:
            print('Error in collate_batch: key=%s' % key)
            raise TypeError

    ret['batch_size'] = batch_size * batch_size_ratio
    return ret

'''
def get_pad_params(desired_size, cur_size):
    pad_total = desired_size - cur_size
    pad_before = pad_total // 2
    pad_after = pad_total - pad_before
    return (pad_before, pad_after)
'''
def pad_tensor(data, pad_size, dim=0):
    """Pad the tensor to the specified size."""
    pad_sizes = [0] * (len(data.shape) * 2)  # Create a list of zeros for all dimensions
    pad_index = dim * 2 + 1  # Calculate the index in the pad_sizes list corresponding to 'dim'
    pad_sizes[pad_index] = pad_size - data.shape[dim]  # Set the padding size for the specified dimension
    return torch.nn.functional.pad(data, pad=tuple(pad_sizes), mode='constant', value=0)

@staticmethod
def collate_batch_torch(batch_list, _unused=False):
    data_dict = defaultdict(list)
    for cur_sample in batch_list:
        for key, val in cur_sample.items():
            data_dict[key].append(val)
    batch_size = len(batch_list)
    ret = {}
    batch_size_ratio = 1

    for key, val in data_dict.items():
        try:
            if key in ['voxels', 'voxel_num_points', 'voxel_features']:
                if isinstance(val[0], list):
                    batch_size_ratio = len(val[0])
                    val = [i for item in val for i in item]
                ret[key] = torch.cat(val, dim=0)
            elif key in ['points', 'voxel_coords']:
                coors = []
                if isinstance(val[0], list):
                    val = [i for item in val for i in item]
                for i, coor in enumerate(val):
                    coor_pad = torch.nn.functional.pad(coor, (1, 0), mode='constant', value=i)
                    coors.append(coor_pad)
                ret[key] = torch.cat(coors, dim=0)
            elif key in ['gt_boxes']:
                max_gt = max([len(x) for x in val])
                batch_gt_boxes3d = torch.zeros((batch_size, max_gt, val[0].shape[-1]), dtype=torch.float32)
                for k in range(batch_size):
                    batch_gt_boxes3d[k, :len(val[k]), :] = val[k]
                ret[key] = batch_gt_boxes3d
            elif key in ['roi_boxes']:
                max_gt = max([x.shape[1] for x in val])
                batch_gt_boxes3d = torch.zeros((batch_size, val[0].shape[0], max_gt, val[0].shape[-1]), dtype=torch.float32)
                for k in range(batch_size):
                    batch_gt_boxes3d[k, :, :val[k].shape[1], :] = val[k]
                ret[key] = batch_gt_boxes3d
            elif key in ['roi_scores', 'roi_labels']:
                max_gt = max([x.shape[1] for x in val])
                batch_gt_boxes3d = torch.zeros((batch_size, val[0].shape[0], max_gt), dtype=torch.float32)
                for k in range(batch_size):
                    batch_gt_boxes3d[k, :, :val[k].shape[1]] = val[k]
                ret[key] = batch_gt_boxes3d
            elif key in ['gt_boxes2d']:
                max_boxes = max([len(x) for x in val])
                batch_boxes2d = torch.zeros((batch_size, max_boxes, val[0].shape[-1]), dtype=torch.float32)
                for k in range(batch_size):
                    if val[k].size > 0:
                        batch_boxes2d[k, :len(val[k]), :] = val[k]
                ret[key] = batch_boxes2d
            elif key in ["images", "depth_maps"]:
                # Get largest image size (H, W)
                max_h = max([image.shape[0] for image in val])
                max_w = max([image.shape[1] for image in val])

                # Change size of images
                images = []
                for image in val:
                    pad_h = get_pad_params(max_h, image.shape[0])
                    pad_w = get_pad_params(max_w, image.shape[1])
                    pad_width = (pad_h, pad_w)
                    pad_value = 0

                    if key == "images":
                        pad_width = (pad_h, pad_w, (0, 0))
                    elif key == "depth_maps":
                        pad_width = (pad_h, pad_w)

                    image_pad = torch.nn.functional.pad(torch.tensor(image), pad=pad_width, mode='constant', value=pad_value)
                    images.append(image_pad)
                ret[key] = torch.stack(images, dim=0)
            elif key in ['calib']:
                ret[key] = val
            elif key in ["points_2d"]:
                max_len = max([len(_val) for _val in val])
                pad_value = 0
                points = []
                for _points in val:
                    pad_width = ((0, max_len-len(_points)), (0, 0))
                    points_pad = torch.nn.functional.pad(torch.tensor(_points), pad=pad_width, mode='constant', value=pad_value)
                    points.append(points_pad)
                ret[key] = torch.stack(points, dim=0)
            elif key in ['camera_imgs']:
                ret[key] = torch.stack([torch.stack(imgs, dim=0) for imgs in val], dim=0)
            elif key in ['voxel_features']:
                max_features_shape = [0, 0]  # Assuming voxel_features are 2D

                # Collect voxel_features and voxel_coords, and find max shapes
                for voxel_features in val:
                    max_features_shape = np.maximum(max_features_shape, voxel_features.shape)
                # Pad and stack
                ret[key] = torch.stack([pad_tensor(vf, max_features_shape[0], dim=0) for vf in val])
            else:
                ret[key] = torch.stack(val, dim=0)
        except:
            print(f'Error in collate_batch: key={key}')
            raise TypeError

    ret['batch_size'] = batch_size * batch_size_ratio
    return ret

