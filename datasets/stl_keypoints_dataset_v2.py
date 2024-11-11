import csv
import os

import numpy as np
from scipy.ndimage import zoom
from stl import mesh as stl_mesh
from torch.utils.data import Dataset

from keypoints.keypoint_model import get_and_transform_keypoints, get_bbox_coordinates
from utils.stl_to_oct import convert_stl_to_volume, remove_corner_cubes
from utils.util import rescale_keypoints, trim_volume_to_size
import open3d as o3d
import torch
import io
import sys

class STLKeypointsDataset(Dataset):
    def __init__(self, root_dir, size=None, resize_to_cube=True, transform=None):
        self.root_dir = root_dir
        self.size = size
        self.resize_to_cube = resize_to_cube
        self.transform = transform

        self.data = []

        self._load_data()

    def __getitem__(self, idx):
        stl_mesh, keypoints = self.get_stl(idx)

        # Sys code is to suppress print outputs from function
        text_trap = io.StringIO()
        sys.stdout = text_trap
        volume = convert_stl_to_volume(stl_mesh, resolution=self.size)
        # now restore stdout function
        sys.stdout = sys.__stdout__
        
        #assert self.size == 88
        #volume = trim_volume_to_size(volume, (56, 35, 88))
        volume = remove_corner_cubes(volume)
        #if self.resize_to_cube:
        #    volume = STLKeypointsDataset._resize(volume, self.size)

        keypoints = rescale_keypoints(keypoints, stl_mesh.min_, stl_mesh.max_, volume.shape)

        if self.transform:
            return self.transform(volume, keypoints, self.get_sample(idx)["filepath"])
        return volume, keypoints

    def get_stl(self, idx):
        sample = self.get_sample(idx)
        # noinspection PyTypeChecker
        filepath, theta1, theta2, x, y, z, rx, ry, rz = sample["filepath"], sample["theta1"], sample["theta2"], \
            sample["x"], sample["y"], sample["z"], sample["rx"], sample["ry"], sample["rz"]

        mesh = stl_mesh.Mesh.from_file(filepath)
        keypoints = get_and_transform_keypoints(theta1, theta2, x, y, z, rx, ry, rz)

        return mesh, keypoints

    def get_sample(self, idx):
        return self.data[idx]

    def __len__(self):
        return len(self.data)

    def get_input_size(self):
        volume_shape = self.__getitem__(0)[0].shape
        return volume_shape[-3:]

    @staticmethod
    def _resize(volume, size):
        volume = volume * 255.0
        # higher order -> better quality, slower
        volume = zoom(volume, np.array([size, size, size]) / np.array(volume.shape), order=3)
        volume = np.clip(volume, 0.0, 255.0)
        volume = volume / 255.0
        return volume

    def _load_data(self):
        with open(os.path.join(self.root_dir, "labels.csv"), 'r', newline='') as csv_file:
            csv_reader = csv.reader(csv_file)
            for row in csv_reader:
                self.data.append({
                    "filepath": f"{os.path.join(self.root_dir, row[0])}.STL",
                    "x": float(row[1]),
                    "y": float(row[2]),
                    "z": float(row[3]),
                    "theta1": float(row[4]),
                    "theta2": float(row[5]),
                    "rx": float(row[6]),
                    "ry": float(row[7]),
                    "rz": float(row[8])
                })


class STLBoundingBoxDataset(Dataset):
    def __init__(self, root_dir, size=(27, 1151, 1935), size_mm=(17.426, 26.136, 10.83), resize_to_cube=True, 
                 transform=None, device='cuda', show_slice_prints=False):
        '''
        Dataset for STL Data, designed for 28-slice date and bounding boxes.
        Size of downsampled OCT dataset as default, since this is the resolution 
        we're working with long term. 
        '''
        self.root_dir = root_dir
        self.size = size
        self.resize_to_cube = resize_to_cube
        self.transform = transform
        self.device = device
        self.show_prints = show_slice_prints
        self.data = []
        
        self.size_mm = size_mm
        size_vox_np = np.array(self.size)
        size_mm_np = np.array(size_mm)
        self.mm_per_vox = np.divide(size_mm_np, size_vox_np)

        self._load_data()

    def __getitem__(self, idx):
        stl_mesh, keypoints, box_points = self.get_stl(idx)
        if self.show_prints:
            volume = convert_stl_to_volume(stl_mesh, resolution=self.size)
        else:
            # Suppress the "Processing layer... prints. These are kind of annoying during training"
            # create a text trap and redirect stdout
            text_trap = io.StringIO()
            sys.stdout = text_trap

            # execute our now mute function
            volume = convert_stl_to_volume(stl_mesh, resolution=self.size)

            # now restore stdout function
            sys.stdout = sys.__stdout__
        #assert self.size == 88
        #volume = trim_volume_to_size(volume, (56, 35, 88))
        volume = remove_corner_cubes(volume)
        if self.resize_to_cube:
            volume = STLKeypointsDataset._resize(volume, self.size)

        keypoints_vox = rescale_keypoints(keypoints, stl_mesh.min_, stl_mesh.max_, volume.shape)
        box_points = rescale_keypoints(box_points, stl_mesh.min_, stl_mesh.max_, volume.shape)
        if self.transform:
            return self.transform(volume, keypoints_vox, keypoints, box_points)
        # Reshape keypoints to be single 1d vector
        
        return volume, keypoints

    def get_stl(self, idx):
        sample = self.get_sample(idx)
        # noinspection PyTypeChecker
        filepath, theta1, theta2, x, y, z, rx, ry, rz = sample["filepath"], sample["theta1"], sample["theta2"], \
            sample["x"], sample["y"], sample["z"], sample["rx"], sample["ry"], sample["rz"]

        mesh = stl_mesh.Mesh.from_file(filepath)
        keypoints = get_and_transform_keypoints(theta1, theta2, x, y, z, rx, ry, rz)
        box_points = get_bbox_coordinates(theta1, theta2, x, y, z, rx, ry, rz)

        return mesh, keypoints, box_points

    def get_sample(self, idx):
        return self.data[idx]

    def __len__(self):
        return len(self.data)

    def get_input_size(self):
        volume_shape = self.__getitem__(0)[0].shape
        return volume_shape[-3:]

    @staticmethod
    def _resize(volume, size):
        volume = volume * 255.0
        # higher order -> better quality, slower
        volume = zoom(volume, np.array([size, size, size]) / np.array(volume.shape), order=3)
        volume = np.clip(volume, 0.0, 255.0)
        volume = volume / 255.0
        return volume

    def _load_data(self):
        with open(os.path.join(self.root_dir, "labels.csv"), 'r', newline='') as csv_file:
            csv_reader = csv.reader(csv_file)
            for row in csv_reader:
                self.data.append({
                    "filepath": f"{os.path.join(self.root_dir, row[0])}.STL",
                    "x": float(row[1]),
                    "y": float(row[2]),
                    "z": float(row[3]),
                    "theta1": float(row[4]),
                    "theta2": float(row[5]),
                    "rx": float(row[6]),
                    "ry": float(row[7]),
                    "rz": float(row[8])
                })


def convert_mesh_to_global_frame(sample):
    import open3d as o3d

    filepath, x, y, z, rx, ry, rz = sample["filepath"], sample["x"], sample["y"], sample["z"], \
        sample["rx"], sample["ry"], sample["rz"]

    mesh = o3d.io.read_triangle_mesh(filepath)
    mesh = mesh.rotate(mesh.get_rotation_matrix_from_xyz(-np.radians((rx, ry, rz))), center=(0, 0, 0))
    mesh = mesh.translate((x, y, z))
    mesh = o3d.geometry.TriangleMesh.compute_triangle_normals(mesh)
    o3d.io.write_triangle_mesh(filepath, mesh)


def convert_all_meshes_to_global_frame(root_dir):
    ds = STLKeypointsDataset(root_dir=root_dir, size=88, resize_to_cube=False)
    for i in range(len(ds)):
        sample = ds.get_sample(i)
        convert_mesh_to_global_frame(sample)


if __name__ == '__main__':
    from utils.vis_util import visualize_stl, visualize_volume

    #ds = STLKeypointsDataset(root_dir="C:/Data/OCT/STLs V2", size=88, resize_to_cube=False)
    #print(f"Len: {len(ds)}")
    convert_all_meshes_to_global_frame('C:\\Users\\Micro Lab ML\\Desktop\\Erik\\OCT Project\\pose\\CAD Data\\Train Data1')
    # idx = 9
    #
    # volume, keypoints = ds[idx]
    # visualize_volume(volume, keypoints=keypoints, point_3d_mode="point")
    #
    # stl_mesh, keypoints = ds.get_stl(idx)
    # visualize_stl(stl_mesh, keypoints=keypoints)

    # from stl import mesh
    # visualize_stl(mesh.Mesh.from_file("C:/Data/OCT/STLs/Sample9-new.STL"))

    # import open3d as o3d
    # convert_mesh_to_global_frame("C:/Data/OCT/STLs")

    # Inspect all volumes
    '''
    for idx in range(0, len(ds), 1):
        print(f"Index: {idx}")
        volume, keypoints = ds[idx]
        visualize_volume(volume, keypoints=keypoints, point_3d_mode="point") '''
