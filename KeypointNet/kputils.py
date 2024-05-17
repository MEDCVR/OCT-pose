import open3d as o3d
import json
import numpy as np
import os

def naive_read_pcd(path):
    lines = open(path, 'r').readlines()
    idx = -1
    for i, line in enumerate(lines):
        if line.startswith('DATA ascii'):
            idx = i + 1
            break
    lines = lines[idx:]
    lines = [line.rstrip().split(' ') for line in lines]
    data = np.asarray(lines)
    pc = np.array(data[:, :3], dtype=np.float32)
    colors = np.array(data[:, -1], dtype=np.int32)
    colors = np.stack([(colors >> 16) & 255, (colors >> 8) & 255, colors & 255], -1)
    return pc, colors

def get_np_voxel_and_keypoints(pcd, label):
    '''
    Converts voxel volume to numpy array in format needed for v2v model.
    Also converts keypoints in label.json file provided by KeypointNet to 
    format expected for v2v model.
    '''

    voxel_grid=o3d.geometry.VoxelGrid.create_from_point_cloud(pcd, voxel_size=0.01)

    shape = (voxel_grid.get_max_bound() - voxel_grid.get_min_bound())/voxel_grid.voxel_size
    shape = shape.astype(np.int32)
    voxels = voxel_grid.get_voxels()
    voxel_numpy = np.zeros((shape[0], shape[1], shape[2]))

    for voxel in voxels:
        idx = voxel.grid_index
        voxel_numpy[idx[0]-1, idx[1]-1, idx[2]-1] = 1 #np.mean(voxel.color)

    # Get keypoints
    keypoints = label["keypoints"]
    kp_list = []
    for keypoint in keypoints:
        kp = np.asarray(keypoint["xyz"])
        kp = np.divide(kp - voxel_grid.get_min_bound(), voxel_grid.voxel_size) # Convert to non-normalized voxel coordinates
        kp_list.append(kp)

    return voxel_numpy, kp_list


def convert_pclouds_to_npy(path, json_path, class_id, classname, out_folder):

    labels = json.load(open(os.path.join(path,'annotations/chair.json')))
    num = 0
    for label in labels:
        model_id = label["model_id"]
    
        pc, colors = naive_read_pcd(os.path.join(path, 'pcds/{}/{}.pcd'.format(class_id, model_id)))
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(pc)
        pcd.colors = o3d.utility.Vector3dVector(colors / 255.)
        
        # Convert to voxel and visualize
        voxnp, keypoints = get_np_voxel_and_keypoints(pcd, label)

        #TODO: change shape of voxel volume to suit v2v (also adjust keypoints accordingly)

        # Save volume and label json
        np.save(os.path.join(out_folder, '{}{}.npy'.format(classname, num)), voxnp)
        with open("{}{}.json".format(classname, num), "w") as outfile: 
            json.dump({keypoints}, outfile)
        num += 1
