import os

import numpy as np
import torch
from datasets.util import farthest_point_sample, pc_normalize
from keypoints.keypoint_calculations import calc_targets_np
from utils.preprocessing import synthetic_to_real
from utils.util import pad_volume_until_divisible_by, rescale_keypoints
from v2v_pose_net.src.coordinate_adjuster import CoordinateAdjuster
from v2v_pose_net.src.v2v_util import generate_heatmap, generate_heatmap_onehot, TensorDict
#import pointcloud.pcloud_util as pc_util
from utils.preprocessing import synthetic_to_real, flip_volume_and_keypoints
from utils.util import ensure_keypoints_within_OCT_vol, rotation_matrix_to_euler
from utils.preprocessing import adjust_black_white_levels
from scipy.ndimage import zoom
from utils.util import pad_volume_until_divisible_by, rescale_keypoints, get_euler_keypoints
from utils.util import ensure_keypoints_within_OCT_vol, ensure_euler_keypoints_within_OCT_vol
from utils.preprocessing import adjust_black_white_levels
import utils.util as util


import numpy as np
import matplotlib.pyplot as plt
import math
import time
from numba import njit, cuda, float64, int32

def adjust_black_white_levels_numpy(data, black_threshold, white_threshold):
    image = np.clip(data, black_threshold, white_threshold)
    image = (image - black_threshold) / (white_threshold - black_threshold)
    image = image * 255
    return image.astype(np.uint8)

def euler_angles_to_rotation_matrix(yaw, pitch, roll):
    cy = math.cos(yaw); sy = math.sin(yaw)
    cp = math.cos(pitch); sp = math.sin(pitch)
    cr = math.cos(roll); sr = math.sin(roll)
    R_z = np.array([[cy, -sy, 0.0], [sy,  cy, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    R_y = np.array([[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp,0.0, cp]], dtype=np.float64)
    R_x = np.array([[1.0,    0.0,   0.0], [0.0,   cr,  -sr], [0.0,   sr,   cr]], dtype=np.float64)
    return R_z @ (R_y @ R_x)

def create_camera_matrix(focal_length, cx, cy):
    return np.array([[focal_length, 0.0, cx], [0.0, focal_length, cy], [0.0, 0.0, 1.0]], dtype=np.float64)

@njit(fastmath=True)
def ray_direction_in_world_numba(u, v, inv_cam, R):
    ray_cam_x = inv_cam[0,0]*u + inv_cam[0,1]*v + inv_cam[0,2]*1.0
    ray_cam_y = inv_cam[1,0]*u + inv_cam[1,1]*v + inv_cam[1,2]*1.0
    ray_cam_z = inv_cam[2,0]*u + inv_cam[2,1]*v + inv_cam[2,2]*1.0
    norm = math.sqrt(ray_cam_x**2 + ray_cam_y**2 + ray_cam_z**2)
    if norm == 0.0: return np.array([0.0, 0.0, 1.0], dtype=np.float64)
    ray_cam_x /= norm; ray_cam_y /= norm; ray_cam_z /= norm
    dir_world_x = R[0,0]*ray_cam_x + R[0,1]*ray_cam_y + R[0,2]*ray_cam_z
    dir_world_y = R[1,0]*ray_cam_x + R[1,1]*ray_cam_y + R[1,2]*ray_cam_z
    dir_world_z = R[2,0]*ray_cam_x + R[2,1]*ray_cam_y + R[2,2]*ray_cam_z
    norm_world = math.sqrt(dir_world_x**2 + dir_world_y**2 + dir_world_z**2)
    if norm_world == 0.0: return np.array([0.0, 0.0, 1.0], dtype=np.float64)
    dir_world_x /= norm_world; dir_world_y /= norm_world; dir_world_z /= norm_world
    return np.array([dir_world_x, dir_world_y, dir_world_z], dtype=np.float64)

@njit(fastmath=True)
def intersect_ray_with_aabb_numba(ray_origin, ray_dir, box_min, box_max):
    tmin = -1e20; tmax = 1e20
    for i in range(3):
        if math.fabs(ray_dir[i]) < 1e-12:
            if ray_origin[i] < box_min[i] or ray_origin[i] > box_max[i]: return (-1.0, -1.0)
        else:
            t1 = (box_min[i] - ray_origin[i]) / ray_dir[i]
            t2 = (box_max[i] - ray_origin[i]) / ray_dir[i]
            t_near = min(t1, t2); t_far = max(t1, t2)
            if t_near > tmin: tmin = t_near
            if t_far < tmax: tmax = t_far
            if tmin > tmax: return (-1.0, -1.0)
    return (tmin, tmax)

@njit(fastmath=True)
def sample_volume_along_ray_numba(volume, sx, sy, sz, ray_origin, ray_dir, tmin, tmax, step_factor=0.5):
    D, H, W = volume.shape
    max_val = 0
    smallest_step_world = min(sx, sy, sz) * step_factor
    t = tmin if tmin > 0 else 0.0
    while t <= tmax:
        p0 = ray_origin[0] + t * ray_dir[0]
        p1 = ray_origin[1] + t * ray_dir[1]
        p2 = ray_origin[2] + t * ray_dir[2]
        x_idx = int(round(p0 / sx + D / 2))
        y_idx = int(round(p1 / sy + H / 2))
        z_idx = int(round(p2 / sz + W / 2))
        if 0 <= x_idx < D and 0 <= y_idx < H and 0 <= z_idx < W:
            val = volume[x_idx, y_idx, z_idx]
            if val > max_val: max_val = val
        t += smallest_step_world
    return max_val

@cuda.jit
def generate_all_mip_views_cuda(volume, scaling, all_R, inv_cam, camera_positions, box_min, box_max, all_mip_images, step_factor):
    block_x, block_y, block_z = cuda.blockIdx.x, cuda.blockIdx.y, cuda.blockIdx.z
    thread_x, thread_y = cuda.threadIdx.x, cuda.threadIdx.y
    bdim_x, bdim_y, bdim_z = cuda.blockDim.x, cuda.blockDim.y, cuda.blockDim.z

    j = block_x * bdim_x + thread_x
    i = block_y * bdim_y + thread_y
    view_index = block_z

    num_views = all_mip_images.shape[0]
    img_h, img_w = all_mip_images.shape[1:]

    if view_index >= num_views or i >= img_h or j >= img_w:
        return

    R = all_R[view_index]
    camera_position = camera_positions[view_index]

    u = j
    v = i

    ray_cam_x = inv_cam[0,0]*u + inv_cam[0,1]*v + inv_cam[0,2]*1.0
    ray_cam_y = inv_cam[1,0]*u + inv_cam[1,1]*v + inv_cam[1,2]*1.0
    ray_cam_z = inv_cam[2,0]*u + inv_cam[2,1]*v + inv_cam[2,2]*1.0

    norm = math.sqrt(ray_cam_x**2 + ray_cam_y**2 + ray_cam_z**2)
    if norm == 0.0:
        dir_world_x = 0.0; dir_world_y = 0.0; dir_world_z = 1.0
    else:
        ray_cam_x /= norm; ray_cam_y /= norm; ray_cam_z /= norm
        dir_world_x = R[0,0]*ray_cam_x + R[0,1]*ray_cam_y + R[0,2]*ray_cam_z
        dir_world_y = R[1,0]*ray_cam_x + R[1,1]*ray_cam_y + R[1,2]*ray_cam_z
        dir_world_z = R[2,0]*ray_cam_x + R[2,1]*ray_cam_y + R[2,2]*ray_cam_z
        norm_world = math.sqrt(dir_world_x**2 + dir_world_y**2 + dir_world_z**2)
        if norm_world == 0.0:
            dir_world_x = 0.0; dir_world_y = 0.0; dir_world_z = 1.0
        else:
            dir_world_x /= norm_world; dir_world_y /= norm_world; dir_world_z /= norm_world

    ox, oy, oz = camera_position[0], camera_position[1], camera_position[2]
    dx, dy, dz = dir_world_x, dir_world_y, dir_world_z

    tmin = -1e20; tmax = 1e20
    for k in range(3):
        if k == 0: origin = ox; direction = dx; bmin = box_min[0]; bmax = box_max[0]
        elif k == 1: origin = oy; direction = dy; bmin = box_min[1]; bmax = box_max[1]
        else: origin = oz; direction = dz; bmin = box_min[2]; bmax = box_max[2]

        if math.fabs(direction) < 1e-12:
            if origin < bmin or origin > bmax: tmin = 1e20; tmax = -1e20; break
            else: continue
        t1 = (bmin - origin) / direction
        t2 = (bmax - origin) / direction
        t_near = min(t1, t2); t_far = max(t1, t2)
        if t_near > tmin: tmin = t_near
        if t_far < tmax: tmax = t_far
        if tmin > tmax: break

    if tmin > tmax or tmax < 0.0:
        all_mip_images[view_index, i, j] = 0
        return

    if tmin < 0.0: tmin = 0.0

    max_val = 0.0  # Change to float
    smallest_step_world = min(scaling[0], scaling[1], scaling[2]) * step_factor
    t = tmin
    while t <= tmax:
        px = ox + t * dx
        py = oy + t * dy
        pz = oz + t * dz
        x_idx = int(round(px / scaling[0] + volume.shape[0] / 2))
        y_idx = int(round(py / scaling[1] + volume.shape[1] / 2))
        z_idx = int(round(pz / scaling[2] + volume.shape[2] / 2))
        if 0 <= x_idx < volume.shape[0] and 0 <= y_idx < volume.shape[1] and 0 <= z_idx < volume.shape[2]:
            val = float(volume[x_idx, y_idx, z_idx])  # Ensure float conversion
            if val > max_val: max_val = val
        t += smallest_step_world

    all_mip_images[view_index, i, j] = max_val  # Store float value directly

@cuda.jit
def generate_all_mip_and_depth_views_cuda(volume,
                                          scaling,              # (sx,sy,sz) voxel size [float64; passed as tuple]
                                          all_R,                # (V,3,3) float64
                                          inv_cam,              # (3,3)  float64
                                          camera_positions,     # (V,3)  float64
                                          box_min, box_max,     # (3,)   float64
                                          all_mip,              # (V,H,W) uint8  (output)
                                          all_depth):           # (V,H,W) float32 (output)
    """For every pixel of every virtual camera:
         • March a ray through the volume
         • Store max intensity  (0‑255)   in `all_mip`
         • Store normalised depth in `all_depth`
    """
    # ───── identify pixel & view this thread is responsible for ─────
    j = cuda.blockIdx.x * cuda.blockDim.x + cuda.threadIdx.x   # col
    i = cuda.blockIdx.y * cuda.blockDim.y + cuda.threadIdx.y   # row
    v = cuda.blockIdx.z                                        # view index
    V, H, W = all_mip.shape
    if v >= V or i >= H or j >= W:
        return
    # ───── fetch matrices / camera pos for this view ─────
    R = all_R[v]
    Cx, Cy, Cz = camera_positions[v]
    # ---- 1) pixel (u=j,v=i)  → ray direction in world ----
    u, v_pix = j, i
    rx = inv_cam[0,0]*u + inv_cam[0,1]*v_pix + inv_cam[0,2]
    ry = inv_cam[1,0]*u + inv_cam[1,1]*v_pix + inv_cam[1,2]
    rz = inv_cam[2,0]*u + inv_cam[2,1]*v_pix + inv_cam[2,2]
    n = math.sqrt(rx*rx + ry*ry + rz*rz)
    if n != 0.:
        rx, ry, rz = rx/n, ry/n, rz/n
    # spin into world frame
    dx = R[0,0]*rx + R[0,1]*ry + R[0,2]*rz
    dy = R[1,0]*rx + R[1,1]*ry + R[1,2]*rz
    dz = R[2,0]*rx + R[2,1]*ry + R[2,2]*rz
    n = math.sqrt(dx*dx + dy*dy + dz*dz)
    if n != 0.:
        dx, dy, dz = dx/n, dy/n, dz/n
    # ---- 2) ray vs. bounding box → tmin/tmax ----
    tmin, tmax = -1e20, 1e20
    for k in range(3):
        origin = (Cx, Cy, Cz)[k]
        direction = (dx, dy, dz)[k]
        bmin = box_min[k]; bmax = box_max[k]
        if abs(direction) < 1e-12:
            if origin < bmin or origin > bmax:
                tmin, tmax = 1e20, -1e20
                break
            continue
        t1 = (bmin - origin)/direction
        t2 = (bmax - origin)/direction
        tn, tf = (t1,t2) if t1<t2 else (t2,t1)
        if tn > tmin: tmin = tn
        if tf < tmax: tmax = tf
        if tmin > tmax:
            break
    if tmin > tmax or tmax < 0.:
        all_mip[v,i,j]   = 0
        all_depth[v,i,j] = -1.0   # “no hit”
        return
    if tmin < 0.:    # start inside volume
        tmin = 0.
    # ---- 3) march the ray ----
    sx, sy, sz = scaling
    step = min(sx, sy, sz) * 0.5      # half‑voxel step
    max_val     = 0.
    t_at_max    = -1.0
    t           = tmin
    D,Hv,Wv = volume.shape
    while t <= tmax:
        # world → voxel index
        x_vox = int(round((Cx + t*dx)/sx + D/2))
        y_vox = int(round((Cy + t*dy)/sy + Hv/2))
        z_vox = int(round((Cz + t*dz)/sz + Wv/2))
        if 0 <= x_vox < D and 0 <= y_vox < Hv and 0 <= z_vox < Wv:
            val = float(volume[x_vox, y_vox, z_vox])
            if val > max_val:
                max_val  = val
                t_at_max = t
        t += step
    # ---- 4) write results ----
    all_mip[v,i,j] = int(max_val)
    if t_at_max < 0.:                       # never saw a bright voxel
        all_depth[v,i,j] = -1.0
    else:
        all_depth[v,i,j] = (t_at_max - tmin) / (tmax - tmin + 1e-12)  # 0…1

def generate_hemisphere_viewpoints(num_views_pitch, num_views_yaw):
    """Generates viewpoints covering the upper hemisphere.

    Args:
      num_views_pitch: Number of pitch angles to sample.
      num_views_yaw: Number of yaw angles to sample.

    Returns:
      A list of dictionaries, where each dictionary contains 'yaw', 'pitch', and 'roll' angles (in radians).
    """

    viewpoints = []

    for i in range(num_views_pitch):
      pitch = math.radians(i * 90 / (num_views_pitch - 1)) # 0 to 90 degrees
    
      for j in range(num_views_yaw):
          yaw = math.radians(j * 360 / num_views_yaw) # 0 to 360 degrees
          viewpoints.append({'yaw': yaw, 'pitch': pitch, 'roll': 0.0})

    return viewpoints

def resize_image(image, new_shape=(224, 224)):
    zoom_factors = (new_shape[0] / image.shape[0], new_shape[1] / image.shape[1])
    resized_image = zoom(image, zoom_factors)
    return resized_image

############# MIP Model data transforms #########################
def transform_StandardMIP(volume, labels, volume_path, config, augmentations=None):
    vol_shape_orig = volume.shape

    volume_orig = volume.copy()

    volume[:, -100//config.downsample_factor[2]:, :] = 0 # Remove the noise at the top of volume

    # MIP TRANSFORMS HERE
    mip_side_view = np.max(volume, axis=0)  # Shape will be (1152, 1936)
    # Top view MIP (Along direction of OCT beam propagation)
    mip_top_view = np.max(volume, axis=1)  # Shape will be (28, 1936)
    # Front view MIP (XZ plane, projection along Y-axis)
    mip_front_view = np.max(volume, axis=2)  # Shape will be (28, 1152)

    # Resize MIP images to 224x224
    mip_top_view_resized = resize_image(mip_top_view, new_shape=(224, 224))
    mip_side_view_resized = resize_image(mip_side_view, new_shape=(224, 224))
    mip_front_view_resized = resize_image(mip_front_view, new_shape=(224, 224))

    # Stack the MIP images along the last axis to create a (224, 224, 3) image
    mip_stack = np.stack([
        mip_top_view_resized,
        mip_side_view_resized,
        mip_front_view_resized
    ], axis=-1)

    #mip_stack = (mip_stack*255).astype(np.uint8)
    mip_stack = mip_stack.astype(np.float32)
    mip_stack = np.transpose(mip_stack, (2, 0, 1))
    mip_stack = adjust_black_white_levels(mip_stack, black_threshold=130/255, white_threshold=180/255)
    mip_stack = (mip_stack - np.min(mip_stack)) / (np.max(mip_stack) - np.min(mip_stack))

    # If we use additional keypoints to get the euler angles, calculate these here
    if config.estimate_euler_angles:
        keypoints = labels['keypoints']
        vol_shape_label = labels['vol_shape_label']
        euler_kps, R = util.get_euler_keypoints2(keypoints, labels)
        keypoints = np.concatenate((keypoints, euler_kps), axis=0) / vol_shape_label * vol_shape_orig
        orientation = R

        keypoints[:6, :] = util.ensure_keypoints_within_OCT_vol(keypoints[:6, :], vol_shape_orig, stepsize=1)
        keypoints[6:, :] = util.ensure_euler_keypoints_within_OCT_vol2(keypoints[2, :], keypoints[6:, :], vol_shape_orig, stepsize=1)
    else:
        keypoints = labels
        orientation = None # We won't need GT euler angles in this case
        ### Moves keypoints that are outside the field of view 
        keypoints = util.ensure_keypoints_within_OCT_vol(keypoints, volume.shape, stepsize=1)

    volume_orig, pad_width = util.pad_volume_until_divisible_by(volume_orig, 8)
    final_vol_shape = volume_orig.shape
    volume_orig = np.expand_dims(volume_orig, axis=0) # Add channel dim

    # Transform keypoints to match the new volumes shape
    ratio = np.divide(final_vol_shape, vol_shape_orig)
    keypoints_vox = keypoints * ratio[None, :] 

    keypoints_norm = keypoints_vox / final_vol_shape
    
    if config.mip_regression:
        rx, ry, rz = rotation_matrix_to_euler(R)
        position, _, theta1, theta2 = calc_targets_np(keypoints_norm)
        target = np.zeros(8, dtype=np.float64)
        target[:3] = position  
        target[3] = rx / 180.0
        target[4] = ry / 90.0
        target[5] = rz / 180.0
        target[6] = theta1 / 90.0  # normalized [-1.0, 1.0]
        target[7] = theta2 / 90.0  # normalized [0.0, 1.0]

        return {
            'input' : torch.tensor(mip_stack, dtype=torch.float32).to(config.device),
            'target' : torch.tensor(target, dtype=torch.float32).to(config.device),
            'vol_path' : volume_path,
            'metrics_dict' : {
                'keypoints_vox' : keypoints_vox,
                'keypoints_mm' : keypoints_norm * config.size_mm,
                'vol_path' : volume_path,
                "vox2mm_ratio" : config.size_mm,
                "orientation": orientation,
                "position_gt": position * config.size_mm,
                "angles_gt" : np.array([rx, ry, rz, theta1, theta2]),
                'trans_pad' : np.array([0, 0, 0]),
                }
        }
    else:
        return {
            'input' : torch.tensor(mip_stack, dtype=torch.float32).to(config.device),
            'target' : torch.tensor(keypoints_norm.flatten(), dtype=torch.float32).to(config.device),
            'vol_path' : volume_path,
            'metrics_dict' : {
                'keypoints_vox' : keypoints_vox,
                'keypoints_mm' : keypoints_norm * config.size_mm,
                'vol_path' : volume_path,
                "vox2mm_ratio" : config.size_mm,
                "orientation": orientation,
                'trans_pad' : np.array([0, 0, 0]),
                }
        }


def transform_GessertMIP(volume, labels, volume_path, config, augmentations=None):
    vol_shape_orig = volume.shape
    volume_orig = volume.copy()

    volume[:, -100//config.downsample_factor[2]:, :] = 0 # Remove the noise at the top of volume
    
    # MIP TRANSFORMS HERE
    mip_top_view = np.max(volume, axis=1)  # Shape will be (28, 1936)
    
    depth_index = np.argmax(volume, axis=1) # Shape will be (Height, Width)
    max_depth_index = volume.shape[1] - 1
    normalized_depth_index = depth_index.astype(np.float32) / max_depth_index

    # Resize MIP images to 224x224
    mip_top_view = resize_image(mip_top_view, new_shape=(224, 224))
    mip_top_view_resized = adjust_black_white_levels(mip_top_view, black_threshold=130/255, white_threshold=180/255)
    
    if mip_top_view_resized.max() == 0 and mip_top_view_resized.min() == 0:
        mip_top_view_resized = adjust_black_white_levels(mip_top_view, black_threshold=100/255, white_threshold=180/255)
        mip_top_view_resized = (mip_top_view_resized - np.min(mip_top_view_resized)) / (np.max(mip_top_view_resized) - np.min(mip_top_view_resized))
    
    mip_top_view_resized = (mip_top_view_resized - np.min(mip_top_view_resized)) / (np.max(mip_top_view_resized) - np.min(mip_top_view_resized))
    
    normalized_depth_index_resized = resize_image(normalized_depth_index, new_shape=(224, 224)) 

    # Stack the MIP images along the last axis to create a (224, 224, 3) image
    mip_stack = np.stack([
        mip_top_view_resized,
        normalized_depth_index_resized
    ], axis=-1)

    #mip_stack = (mip_stack*255).astype(np.uint8)
    mip_stack = mip_stack.astype(np.float32)
    mip_stack = np.transpose(mip_stack, (2, 0, 1))

    # If we use additional keypoints to get the euler angles, calculate these here
    if config.estimate_euler_angles:
        keypoints = labels['keypoints']
        vol_shape_label = labels['vol_shape_label']
        euler_kps, R = util.get_euler_keypoints2(keypoints, labels)
        keypoints = np.concatenate((keypoints, euler_kps), axis=0) / vol_shape_label * vol_shape_orig
        orientation = R

        keypoints[:6, :] = util.ensure_keypoints_within_OCT_vol(keypoints[:6, :], vol_shape_orig, stepsize=1)
        keypoints[6:, :] = util.ensure_euler_keypoints_within_OCT_vol2(keypoints[2, :], keypoints[6:, :], vol_shape_orig, stepsize=1)
    else:
        keypoints = labels
        orientation = None # We won't need GT euler angles in this case
        ### Moves keypoints that are outside the field of view 
        keypoints = util.ensure_keypoints_within_OCT_vol(keypoints, volume.shape, stepsize=1)

    volume_orig, pad_width = util.pad_volume_until_divisible_by(volume_orig, 8)
    final_vol_shape = volume_orig.shape
    volume_orig = np.expand_dims(volume_orig, axis=0) # Add channel dim

    # Transform keypoints to match the new volumes shape
    ratio = np.divide(final_vol_shape, vol_shape_orig)
    keypoints_vox = keypoints * ratio[None, :] 

    keypoints_norm = keypoints_vox / final_vol_shape
    
    if config.mip_regression:
        rx, ry, rz = rotation_matrix_to_euler(R)
        position, _, theta1, theta2 = calc_targets_np(keypoints_norm)
        target = np.zeros(8, dtype=np.float64)
        target[:3] = position  
        target[3] = rx / 180.0
        target[4] = ry / 90.0
        target[5] = rz / 180.0
        target[6] = theta1 / 90.0  # normalized [-1.0, 1.0]
        target[7] = theta2 / 90.0  # normalized [0.0, 1.0]

        return {
            'input' : torch.tensor(mip_stack, dtype=torch.float32).to(config.device),
            'target' : torch.tensor(target, dtype=torch.float32).to(config.device),
            'vol_path' : volume_path,
            'metrics_dict' : {
                'keypoints_vox' : keypoints_vox,
                'keypoints_mm' : keypoints_norm * config.size_mm,
                'vol_path' : volume_path,
                "vox2mm_ratio" : config.size_mm,
                "orientation": orientation,
                "position_gt": position * config.size_mm,
                "angles_gt" : np.array([rx, ry, rz, theta1, theta2]),
                'trans_pad' : np.array([0, 0, 0]),
                }
        }
    else:
        return {
            'input' : torch.tensor(mip_stack, dtype=torch.float32).to(config.device),
            'target' : torch.tensor(keypoints_norm.flatten(), dtype=torch.float32).to(config.device),
            'vol_path' : volume_path,
            'metrics_dict' : {
                'keypoints_vox' : keypoints_vox,
                'keypoints_mm' : keypoints_norm * config.size_mm,
                'vol_path' : volume_path,
                "vox2mm_ratio" : config.size_mm,
                "orientation": orientation,
                'trans_pad' : np.array([0, 0, 0])
                }
        }
        
        
def transform_MultiViewMIP(volume, labels, volume_path, config, augmentations=None):
    ''' Transforms data to convert 3D Volume into 2D MIP images from three sides of the volume
    '''

    vol_shape_orig = volume.shape

    volume_orig = volume.copy()

    volume[:, -100//config.downsample_factor[2]:, :] = 0 # Remove the noise at the top of volume
    
    # print("Volume max and min: ", volume.max(), volume.min())
    volume = adjust_black_white_levels_numpy(volume * 255, black_threshold=130, white_threshold=160)
    # print("Volume thresholded max and min: ", volume.max(), volume.min())

    # Ensure volume is not empty after thresholding
    if volume.max() == 0:
        volume = volume_orig.copy()
        volume[:, -100//config.downsample_factor[2]:, :] = 0 # Remove the noise at the top of volume
        volume = volume * 255
        # print("Volume is still empty after thresholding ...")
        # print("No thresholding applied max and min: ", volume.max(), volume.min())

    # Ensure volume is contiguous and in the correct orientation
    volume = np.ascontiguousarray(np.transpose(volume, (2, 0, 1)))
    volume = np.transpose(volume, (1,0,2))
    #print(volume.shape)
    oct_volume = volume.copy()  # Make a copy to ensure no negative strides
    #print("oct volume max: ", oct_volume.max())
    scaling = (15.876 * 39, 13.481 * config.downsample_factor[1], 9.375 * config.downsample_factor[2])
    image_size = (config.image_size, config.image_size)  # (height, width)
    focal_length = float(config.image_size*1.5)
    principal_point = (image_size[1] / 2, image_size[0] / 2)
    camera_position = np.array([0.0, 0.0, -40000.0], dtype=np.float64)
    box_min = np.array([-(oct_volume.shape[0]/2)*scaling[0], -(oct_volume.shape[1]/2)*scaling[1], -(oct_volume.shape[2]/2)*scaling[2]], dtype=np.float64)
    box_max = np.array([(oct_volume.shape[0]/2)*scaling[0], (oct_volume.shape[1]/2)*scaling[1], (oct_volume.shape[2]/2)*scaling[2]], dtype=np.float64)

    num_views = config.num_views
    num_views_pitch = round(math.sqrt(config.num_views))  # Adjust for desired density in pitch
    num_views_yaw = round(math.sqrt(config.num_views))    # Adjust for desired density in yaw
    
    # Viewpoints generator
    viewpoints = generate_hemisphere_viewpoints(num_views_pitch, num_views_yaw)

    R_matrices = []
    camera_positions = []
    for vp in viewpoints:
        # Calculate the rotation matrix
        R = euler_angles_to_rotation_matrix(vp['yaw'], vp['pitch'], vp['roll'])
        R_matrices.append(R)
        # Move camera from origin using transformation
        new_camera_position = - (R @ -camera_position)
        camera_positions.append(new_camera_position)
        
    
    volume_gpu = cuda.to_device(oct_volume)
    R_matrices_gpu = cuda.to_device(np.array(R_matrices))
    camera_positions_gpu = cuda.to_device(np.array(camera_positions))
    inv_cam_gpu = cuda.to_device(np.linalg.inv(create_camera_matrix(focal_length, principal_point[0], principal_point[1])))
    box_min_gpu = cuda.to_device(box_min)
    box_max_gpu = cuda.to_device(box_max)
    # Allocate memory for all MIP images on the GPU
    all_mip_images_gpu = cuda.device_array((num_views, image_size[0], image_size[1]), dtype=np.uint8)

    # Define CUDA grid dimensions for 3D grid
    threads_per_block = (16, 16, 1)
    blocks_per_grid_x = math.ceil(image_size[1] / threads_per_block[0])
    blocks_per_grid_y = math.ceil(image_size[0] / threads_per_block[1])
    blocks_per_grid_z = num_views
    blocks_per_grid = (int(blocks_per_grid_x), int(blocks_per_grid_y), int(blocks_per_grid_z))


    # Launch the CUDA kernel
    generate_all_mip_views_cuda[blocks_per_grid, threads_per_block](
        volume_gpu,
        scaling,
        R_matrices_gpu,
        inv_cam_gpu,
        camera_positions_gpu,
        box_min_gpu,
        box_max_gpu,
        all_mip_images_gpu,
        0.5
    )

    # Wait for the kernel to finish
    cuda.synchronize()
    
    # Retrieve the MIP images from the GPU
    all_mip_images = all_mip_images_gpu.copy_to_host()
    all_mip_images = (all_mip_images - np.min(all_mip_images)) / (np.max(all_mip_images) - np.min(all_mip_images))
    # print(f"Volume path: {volume_path}")
    # print(f"All mip images Min value: {np.min(all_mip_images)}, Max value: {np.max(all_mip_images)}")

    # If we use additional keypoints to get the euler angles, calculate these here
    if config.estimate_euler_angles:
        keypoints = labels['keypoints']
        vol_shape_label = labels['vol_shape_label']
        euler_kps, R = util.get_euler_keypoints2(keypoints, labels)
        keypoints = np.concatenate((keypoints, euler_kps), axis=0) / vol_shape_label * vol_shape_orig
        orientation = R

        keypoints[:6, :] = util.ensure_keypoints_within_OCT_vol(keypoints[:6, :], vol_shape_orig, stepsize=1)
        keypoints[6:, :] = util.ensure_euler_keypoints_within_OCT_vol2(keypoints[2, :], keypoints[6:, :], vol_shape_orig, stepsize=1)
    else:
        keypoints = labels
        orientation = None # We won't need GT euler angles in this case
        ### Moves keypoints that are outside the field of view 
        keypoints = util.ensure_keypoints_within_OCT_vol(keypoints, volume.shape, stepsize=1)

    volume_orig, pad_width = util.pad_volume_until_divisible_by(volume_orig, 8)
    final_vol_shape = volume_orig.shape
    volume_orig = np.expand_dims(volume_orig, axis=0) # Add channel dim

    # Transform keypoints to match the new volumes shape
    ratio = np.divide(final_vol_shape, vol_shape_orig)
    keypoints_vox = keypoints * ratio[None, :] 

    keypoints_norm = keypoints_vox / final_vol_shape
    
    if config.mip_regression:
        rx, ry, rz = rotation_matrix_to_euler(R)
        position, _, theta1, theta2 = calc_targets_np(keypoints_norm)
        target = np.zeros(8, dtype=np.float64)
        target[:3] = position  
        target[3] = rx / 180.0
        target[4] = ry / 90.0
        target[5] = rz / 180.0
        target[6] = theta1 / 90.0  # normalized [-1.0, 1.0]
        target[7] = theta2 / 90.0  # normalized [0.0, 1.0]

        return {
            'input' : torch.tensor(all_mip_images, dtype=torch.float32).to(config.device),
            'target' : torch.tensor(target, dtype=torch.float32).to(config.device),
            'vol_path' : volume_path,
            'metrics_dict' : {
                'keypoints_vox' : keypoints_vox,
                'keypoints_mm' : keypoints_norm * config.size_mm,
                'vol_path' : volume_path,
                "vox2mm_ratio" : config.size_mm,
                "orientation": orientation,
                "position_gt": position * config.size_mm,
                "angles_gt" : np.array([rx, ry, rz, theta1, theta2]),
                'trans_pad' : np.array([0, 0, 0]),
                }
        }

    else:
        return {
            'input' : torch.tensor(all_mip_images, dtype=torch.float32).to(config.device),
            'target' : torch.tensor(keypoints_norm.flatten(), dtype=torch.float32).to(config.device),
            'vol_path' : volume_path,
            'metrics_dict' : {
                'keypoints_vox' : keypoints_vox,
                'keypoints_mm' : keypoints_norm * config.size_mm,
                'vol_path' : volume_path,
                'trans_pad' : np.array([0, 0, 0]),
                "vox2mm_ratio" : config.size_mm,
                "sigma" : config.sigma,
                "orientation": orientation,
                'trans_pad' : np.array([0, 0, 0]),
                }   
        }
        
def transform_MultiViewMIPDepth(volume, labels, volume_path, config, augmentations=None):
    """
    Returns:
        dict with 'input':  tensor shape (2*num_views, H, W)
               'target':   (same format as before)
               plus metrics_dict …
    """
    vol_shape_orig = volume.shape
    volume_orig    = volume.copy()
    # ─── 1. basic clean‑up & threshold ───
    volume[:, -100//config.downsample_factor[2]:, :] = 0
    volume = adjust_black_white_levels_numpy(volume*255, 130, 160)
    if volume.max() == 0:
        volume = volume_orig*255                        # fall‑back
    # make memory contiguous & reorder to (D,H,W)
    volume = np.ascontiguousarray(np.transpose(volume, (2,0,1)))  # W,D,H → D,W,H
    volume = np.transpose(volume, (1,0,2))                         # → D,H,W   (same as before)
    oct_volume = volume.copy()
    # ─── 2. describe voxel size & camera grid ───
    scaling      = (15.876*39, 13.481*config.downsample_factor[1], 9.375*config.downsample_factor[2])
    imsize       = (config.image_size, config.image_size)
    f            = float(config.image_size*1.5)
    cx, cy       = imsize[1]/2, imsize[0]/2
    C0           = np.array([0.,0.,-40000.],np.float64)
    box_min = np.array([-(oct_volume.shape[0]/2)*scaling[0],
                        -(oct_volume.shape[1]/2)*scaling[1],
                        -(oct_volume.shape[2]/2)*scaling[2]], dtype=np.float64)
    box_max = -box_min
    vp_pitch = round(math.sqrt(config.num_views))
    vp_yaw   = round(math.sqrt(config.num_views))
    vps      = generate_hemisphere_viewpoints(vp_pitch, vp_yaw)
    R_mats, C_list = [], []
    for vp in vps:
        R = euler_angles_to_rotation_matrix(vp['yaw'], vp['pitch'], vp['roll'])
        R_mats.append(R)
        C_list.append(-(R @ -C0))
    R_mats = np.array(R_mats);   C_list = np.array(C_list)
    num_views = len(R_mats)
    # ─── 3. allocate & launch CUDA ───
    volume_gpu       = cuda.to_device(oct_volume)
    R_gpu            = cuda.to_device(R_mats)
    C_gpu            = cuda.to_device(C_list)
    inv_cam_gpu      = cuda.to_device(np.linalg.inv(create_camera_matrix(f,cx,cy)))
    box_min_gpu      = cuda.to_device(box_min)
    box_max_gpu      = cuda.to_device(box_max)
    all_mip_gpu      = cuda.device_array((num_views, imsize[0], imsize[1]), dtype=np.uint8)
    all_depth_gpu    = cuda.device_array((num_views, imsize[0], imsize[1]), dtype=np.float32)
    threads = (16,16,1)
    blocks  = (math.ceil(imsize[1]/threads[0]),
               math.ceil(imsize[0]/threads[1]),
               num_views)
    generate_all_mip_and_depth_views_cuda[blocks,threads](
        volume_gpu, scaling, R_gpu, inv_cam_gpu,
        C_gpu, box_min_gpu, box_max_gpu,
        all_mip_gpu, all_depth_gpu)
    cuda.synchronize()
    # ─── 4. bring back to host & normalise ───
    mip   = all_mip_gpu.copy_to_host().astype(np.float32) / 255.0
    depth = all_depth_gpu.copy_to_host()                  # already 0…1 (or −1)
    # optional: map depth==‑1 to 0
    depth[depth < 0.] = 0.
    # stack: (V,2,H,W) → (2V,H,W)   ← channels‑first for CNN
    all_mip_images = np.stack([mip, depth], axis=1).reshape(num_views*2, imsize[0], imsize[1])
    # ─── 5. keypoints & targets exactly as in your old function ───
    # If we use additional keypoints to get the euler angles, calculate these here
    if config.estimate_euler_angles:
        keypoints = labels['keypoints']
        vol_shape_label = labels['vol_shape_label']
        euler_kps, R = util.get_euler_keypoints2(keypoints, labels)
        keypoints = np.concatenate((keypoints, euler_kps), axis=0) / vol_shape_label * vol_shape_orig
        orientation = R
        keypoints[:6, :] = util.ensure_keypoints_within_OCT_vol(keypoints[:6, :], vol_shape_orig, stepsize=1)
        keypoints[6:, :] = util.ensure_euler_keypoints_within_OCT_vol2(keypoints[2, :], keypoints[6:, :], vol_shape_orig, stepsize=1)
    else:
        keypoints = labels
        orientation = None # We won't need GT euler angles in this case
        ### Moves keypoints that are outside the field of view
        keypoints = util.ensure_keypoints_within_OCT_vol(keypoints, volume.shape, stepsize=1)
    volume_orig, pad_width = util.pad_volume_until_divisible_by(volume_orig, 8)
    final_vol_shape = volume_orig.shape
    volume_orig = np.expand_dims(volume_orig, axis=0) # Add channel dim
    # Transform keypoints to match the new volumes shape
    ratio = np.divide(final_vol_shape, vol_shape_orig)
    keypoints_vox = keypoints * ratio[None, :]
    keypoints_norm = keypoints_vox / final_vol_shape
    if config.mip_regression:
        rx, ry, rz = rotation_matrix_to_euler(R)
        position, _, theta1, theta2 = calc_targets_np(keypoints_norm)
        target = np.zeros(8, dtype=np.float64)
        target[:3] = position
        target[3] = rx / 180.0
        target[4] = ry / 90.0
        target[5] = rz / 180.0
        target[6] = theta1 / 90.0  # normalized [-1.0, 1.0]
        target[7] = theta2 / 90.0  # normalized [0.0, 1.0]
        return {
            'input' : torch.tensor(all_mip_images, dtype=torch.float32).to(config.device),
            'target' : torch.tensor(target, dtype=torch.float32).to(config.device),
            'vol_path' : volume_path,
            'metrics_dict' : {
                'keypoints_vox' : keypoints_vox,
                'keypoints_mm' : keypoints_norm * config.size_mm,
                'vol_path' : volume_path,
                "vox2mm_ratio" : config.size_mm,
                "orientation": orientation,
                "position_gt": position * config.size_mm,
                "angles_gt" : np.array([rx, ry, rz, theta1, theta2])
                }
        }
    else:
        return {
            'input' : torch.tensor(all_mip_images, dtype=torch.float32).to(config.device),
            'target' : torch.tensor(keypoints_norm.flatten(), dtype=torch.float32).to(config.device),
            'vol_path' : volume_path,
            'metrics_dict' : {
                'keypoints_vox' : keypoints_vox,
                'keypoints_mm' : keypoints_norm * config.size_mm,
                'vol_path' : volume_path,
                'trans_pad' : np.array([0, 0, 0]),
                "vox2mm_ratio" : config.size_mm,
                "sigma" : config.sigma,
                "orientation": orientation
                }
        }