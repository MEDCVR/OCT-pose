import math
from datetime import datetime
import os
import json

import git
import numpy as np
import open3d as o3d
from stl import mesh as stl_mesh

from keypoints.keypoint_model import get_keypoints
from utils.stl_to_oct import convert_stl_to_volume
from utils.util import rotate_3d_points, rescale_keypoints
from utils.vis_util import visualize_volume, visualize_stl


def extract_angles(filepath: str):
    theta1, theta2 = filepath.split("/")[-1].split(".")[0].split("_")
    theta1, theta2 = theta1[1:], theta2[1:]
    return int(theta1), int(theta2)


def calc_volume_size(depth: int):
    """
    Calculates volume size based on the depth of the original volume.
    The volume size is returned as a tuple (width, height, depth) where depth equals given depth.
    """
    DEPTH, HEIGHT, WIDTH = 373, 154, 249

    depth_new = depth
    height_new = math.floor(HEIGHT * depth_new / DEPTH)
    width_new = math.floor(WIDTH * depth_new / DEPTH)

    return np.array([width_new, height_new, depth_new])


def find_random_translation_and_rotation(keypoints, keypoint_origin, volume_size,
                                         tolerance_percentage=0.1, max_iterations=10_000):
    """
    Finds random translation and rotation that keeps all keypoints inside the volume.
    tolerance_percentage is the percentage of the volume size that the keypoints can be outside the volume.
    """
    min_allowed_coords = -volume_size * tolerance_percentage
    max_allowed_coords = volume_size * (1 + tolerance_percentage)
    for i in range(max_iterations):
        x, y, z = np.random.uniform(min_allowed_coords, max_allowed_coords, size=3)
        rx, ry, rz = np.random.randint(0, 360, size=3)

        out_keypoints = keypoints.copy()
        out_keypoints = rotate_3d_points(out_keypoints, (rx, ry, rz), center=keypoint_origin)
        out_keypoints += np.array([x, y, z])

        if np.all(out_keypoints > min_allowed_coords) and np.all(out_keypoints < max_allowed_coords):
            return out_keypoints, x, y, z, rx, ry, rz
    raise ValueError(f"Reached max iterations {max_iterations}")


def generate_sample(filepath, target_size, output_dir, uid, date_time, commit_hash):
    # Given a voxel volume, aligned keypoints and volume size.
    uid = str(uid)
    mesh_volume_size = np.array([17.5, 10.9, 26.2])

    theta1, theta2 = extract_angles(filepath)

    mesh = o3d.io.read_triangle_mesh(filepath)

    gripper_origin = np.array([0.8, 2.3, 1.3])
    keypoints = get_keypoints(theta1, theta2)
    keypoints += gripper_origin

    # Apply random translations/rotations to the keypoints and check if they are still inside the volume. If not, repeat.
    keypoints, x, y, z, rx, ry, rz = find_random_translation_and_rotation(keypoints, gripper_origin, mesh_volume_size)

    # Perform rotations
    # Please note that applying all transformations at once will not produce the same result as applying them one by one.
    # mesh = mesh.rotate(mesh.get_rotation_matrix_from_xyz(np.radians((rx, ry, rz))), center=gripper_origin)  # incorrect
    mesh = mesh.rotate(mesh.get_rotation_matrix_from_xyz(np.radians((rx, 0, 0))), center=gripper_origin)
    mesh = mesh.rotate(mesh.get_rotation_matrix_from_xyz(np.radians((0, ry, 0))), center=gripper_origin)
    mesh = mesh.rotate(mesh.get_rotation_matrix_from_xyz(np.radians((0, 0, rz))), center=gripper_origin)

    # Perform translations
    mesh = mesh.translate((x, y, z))

    # Insert corner points so that the mesh has (proportionally) the same size as the volume
    cube0 = o3d.geometry.TriangleMesh.create_box(width=0.1, height=0.1, depth=0.1)

    cube1 = o3d.geometry.TriangleMesh.create_box(width=0.1, height=0.1, depth=0.1)
    cube1 = cube1.translate(mesh_volume_size)

    mesh += cube0 + cube1

    # Visualize STL mesh
    mesh = o3d.geometry.TriangleMesh.compute_triangle_normals(mesh)
    o3d.io.write_triangle_mesh(f"{os.path.join(output_dir, uid)}.STL", mesh)
    mesh = stl_mesh.Mesh.from_file(f"{os.path.join(output_dir, uid)}.STL")
    # visualize_stl(mesh, keypoints=np.concatenate([keypoints, [volume_size, [0, 0, 0]]]))

    # Convert to voxel volume
    # determines how the current volume (defined by mesh.min_ and mesh.max_) compares to the target volume (defined by
    # corner points or volume_size). +0.1 is to account for the corner cubes of size 0.1 that were added to the mesh.
    volume_scale_factor = (mesh.max_ - mesh.min_) / (mesh_volume_size + 0.1)

    volume = convert_stl_to_volume(mesh, resolution=(target_size * volume_scale_factor).astype(np.int32))
    keypoints = rescale_keypoints(keypoints, mesh.min_, mesh.max_, volume.shape)

    # Cut out the parts outside the target volume
    volume_start_coord = rescale_keypoints([[0, 0, 0]], mesh.min_, mesh.max_, volume.shape)[0].astype(np.int32)

    volume = volume[volume_start_coord[0]:volume_start_coord[0] + target_size[0],
                    volume_start_coord[1]:volume_start_coord[1] + target_size[1],
                    volume_start_coord[2]:volume_start_coord[2] + target_size[2]]
    keypoints -= volume_start_coord

    # Visualize voxel volume
    # visualize_volume(volume, keypoints=keypoints, point_3d_mode="point")

    # Save the volume and metadata
    with open(f"{os.path.join(output_dir, uid)}.npy", "wb") as f:
        np.save(f, volume)
    with open(f"{os.path.join(output_dir, uid)}.json", "w") as f:
        json.dump({
            "keypoints": keypoints.tolist(),
            "volume_size": target_size.tolist(),
            "origin": gripper_origin.tolist(),
            "translation": np.array([x, y, z]).tolist(),
            "rotation": np.array([rx, ry, rz]).tolist(),
            "theta1": theta1,
            "theta2": theta2,
            "commit_hash": commit_hash,
            "date_time": date_time,
        }, f)


if __name__ == '__main__':
    input_dir = "C:/Data/OCT/STLs Raw/"
    output_dir = "C:/Data/OCT/STLs V3/"
    num_generations_per_sample = 3
    target_size = calc_volume_size(200)
    date_time: str = datetime.now().strftime("%d-%m-%Y_%H:%M:%S")
    commit_hash: str = git.Repo(search_parent_directories=True).head.object.hexsha

    # generate_sample("C:/Data/OCT/STLs Raw/w30_f50.STL", target_size, output_dir, 0, date_time, commit_hash)

    uid = 0
    for filename in os.listdir(input_dir):
        for _ in range(num_generations_per_sample):
            filepath = os.path.join(input_dir, filename)
            generate_sample(filepath, target_size, output_dir, uid, date_time, commit_hash)
            uid += 1
