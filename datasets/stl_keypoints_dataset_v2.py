import csv
import os

import numpy as np
import open3d as o3d
from scipy.ndimage import zoom
from torch.utils.data import Dataset

from keypoints.keypoint_model import get_and_transform_keypoints
from utils.stl_to_oct import convert_stl_to_volume, remove_corner_cubes
from utils.util import rescale_keypoints, open3d_to_numpy_stl, trim_volume_to_size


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

        volume = convert_stl_to_volume(stl_mesh, resolution=self.size)
        # volume = trim_volume_to_size(volume, (134, 83, 200))
        volume = remove_corner_cubes(volume)
        if self.resize_to_cube:
            volume = STLKeypointsDataset._resize(volume, self.size)

        keypoints = rescale_keypoints(keypoints, stl_mesh.min_, stl_mesh.max_, volume.shape)

        if self.transform:
            return self.transform(volume, keypoints)
        return volume, keypoints

    def get_stl(self, idx):
        sample = self.data[idx]
        # noinspection PyTypeChecker
        filepath, theta1, theta2, x, y, z, rx, ry, rz = sample["filepath"], sample["theta1"], sample["theta2"], \
            sample["x"], sample["y"], sample["z"], sample["rx"], sample["ry"], sample["rz"]

        mesh = o3d.io.read_triangle_mesh(filepath)
        mesh = mesh.rotate(mesh.get_rotation_matrix_from_xyz(-np.radians((rx, ry, rz))), center=(0, 0, 0))
        mesh = mesh.translate((x, y, z))
        mesh = o3d.geometry.TriangleMesh.compute_triangle_normals(mesh)
        # o3d.io.write_triangle_mesh(filepath.replace(".STL", "-new.STL"), mesh)
        mesh = open3d_to_numpy_stl(mesh)

        keypoints = get_and_transform_keypoints(theta1, theta2, x, y, z, rx, ry, rz)

        return mesh, keypoints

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


if __name__ == '__main__':
    from utils.vis_util import visualize_stl, visualize_volume

    ds = STLKeypointsDataset(root_dir="C:/Data/OCT/STLs", size=200, resize_to_cube=False)
    print(f"Len: {len(ds)}")

    idx = 9

    volume, keypoints = ds[idx]
    visualize_volume(volume, keypoints=keypoints, point_3d_mode="point")

    stl_mesh, keypoints = ds.get_stl(idx)
    visualize_stl(stl_mesh, keypoints=keypoints)

    # from stl import mesh
    # visualize_stl(mesh.Mesh.from_file("C:/Data/OCT/STLs/Sample9-new.STL"))
