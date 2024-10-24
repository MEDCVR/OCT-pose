import json
import os
from datetime import datetime
from functools import partial

import git
import numpy as np
import open3d as o3d
from stl import mesh as stl_mesh
from tqdm import tqdm

from keypoints.keypoint_model import get_keypoints
from utils.stl_to_oct import convert_stl_to_volume
from utils.util import rotate_3d_points, rescale_keypoints, calc_volume_size
from utils.vis_util import visualize_volume, visualize_stl


def extract_angles(filepath: str):
    theta1, theta2 = filepath.split("/")[-1].split(".")[0].split("_")
    theta1, theta2 = theta1[1:], theta2[1:]
    return int(theta1), int(theta2)


def find_random_translation_and_rotation(keypoints, keypoint_origin, volume_size,
                                         tolerance_percentage=-0.05, max_iterations=10_000):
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


def generate_low_and_high_res_keypoint(mesh, keypoints, volume_shape, volume, target_size):
    high_res_shape = (1096 // 4, 1152 // 4, 1936 // 4)
    volume_high_res = np.zeros(high_res_shape)

    keypoints_28 = rescale_keypoints(keypoints, mesh.min_, mesh.max_, np.array(volume_shape) - 1)
    keypoints_1096 = rescale_keypoints(keypoints, mesh.min_, mesh.max_, np.array(volume_high_res.shape) - 1)

    # Cut out the parts outside the target volume
    volume_start_coord_28 = rescale_keypoints([[0, 0, 0]], mesh.min_, mesh.max_,
                                              np.array(volume_shape) - 1)[0].astype(np.int32)

    volume = volume[volume_start_coord_28[0]:volume_start_coord_28[0] + target_size[0],
             volume_start_coord_28[1]:volume_start_coord_28[1] + target_size[1],
             volume_start_coord_28[2]:volume_start_coord_28[2] + target_size[2]]
    keypoints_28 -= volume_start_coord_28

    ## REPEAT FOR HIGH RES VOLUME
    volume_start_coord_1096 = rescale_keypoints([[0, 0, 0]], mesh.min_, mesh.max_,
                                                np.array(volume_high_res.shape) - 1)[0].astype(np.int32)
    volume_high_res = volume_high_res[volume_start_coord_1096[0]:volume_start_coord_1096[0] + high_res_shape[0],
                      volume_start_coord_1096[1]:volume_start_coord_1096[1] + high_res_shape[1],
                      volume_start_coord_1096[2]:volume_start_coord_1096[2] + high_res_shape[2]]
    keypoints_1096 -= volume_start_coord_1096

    return keypoints_28, keypoints_1096 * 4


def trim_volume(volume, target_shape=(28, 1152, 1936)):
    # Ensure the array has at least as many dimensions as the target shape
    assert len(volume.shape) == len(target_shape), "Volume shape does not match the target shape in dimensions"

    # Create slices for each dimension based on the target shape
    slices = tuple(slice(0, min(vol_dim, target_dim)) for vol_dim, target_dim in zip(volume.shape, target_shape))

    # Apply the slices to trim the volume
    trimmed_volume = volume[slices]

    return trimmed_volume


def generate_volume(mesh, keypoints, mesh_volume_size, target_size):
    # determines how the current volume (defined by mesh.min_ and mesh.max_) compares to the target volume (defined by
    # corner points or volume_size). +0.1 is to account for the corner cubes of size 0.1 that were added to the mesh.
    volume_scale_factor = (mesh.max_ - mesh.min_) / (mesh_volume_size + 0.1)
    print("Mesh Min, Max: ", mesh.min_, mesh.max_)
    print("Mesh Volume Size: ", mesh_volume_size)
    print("Target Size, Volume Scale Factor, Product: ", target_size, volume_scale_factor,
          target_size * volume_scale_factor)

    volume = convert_stl_to_volume(mesh, resolution=np.round(target_size * volume_scale_factor))

    keypoints_28, keypoints_1096 = generate_low_and_high_res_keypoint(mesh, keypoints, volume.shape, volume, target_size)

    # Volume can be slightly higher sometimes depending on pose of gripper in volume, where part of it goes outside.
    # But keypoints are always inside the volume. So we trim the volume to the target size.
    volume = trim_volume(volume, target_shape=target_size)
    print("Trimmed Volume shape: ", volume.shape)
    return volume, keypoints_28, keypoints_1096


def generate_sample(filename, uid, target_size, input_dir, output_dir, date_time, commit_hash):
    filepath = os.path.join(input_dir, filename)

    # Given a voxel volume, aligned keypoints and volume size.
    uid = str(uid)
    mesh_volume_size = np.array([17.5, 10.9, 26.2])  # DEPTH, HEIGHT, WIDTH in mm

    theta1, theta2 = extract_angles(filepath)

    mesh = o3d.io.read_triangle_mesh(filepath)

    gripper_origin = np.array([0.8, 2.3, 1.3])
    keypoints = get_keypoints(theta1, theta2)
    keypoints += gripper_origin

    # print(keypoints)
    # Apply random translations/rotations to the keypoints and check if they are still inside the volume. If not, repeat.
    keypoints, x, y, z, rx, ry, rz = find_random_translation_and_rotation(keypoints, gripper_origin, mesh_volume_size)
    # print(keypoints)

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
    # visualize_stl(mesh, keypoints=np.concatenate([keypoints, [mesh_volume_size, [0, 0, 0]]]))

    # Convert to voxel volume
    volume, keypoints, keypoints_1096 = generate_volume(mesh, keypoints, mesh_volume_size, target_size)
    print(volume.shape)
    print(keypoints)
    print("Keypoints 1096: ", keypoints_1096)

    # Visualize voxel volume
    # volume = np.repeat(volume, 8, axis=0) this is mainly for scaling the 28 slices up so its easier to visualize
    # keypoints[:, 0] *= 8
    visualize_volume(volume, keypoints=keypoints, point_3d_mode="point")

    # Save the volume and metadata
    with open(f"{os.path.join(output_dir, uid)}.npy", "wb") as f:
        np.save(f, volume.astype(np.uint8))
    with open(f"{os.path.join(output_dir, uid)}.json", "w") as f:
        json.dump({
            "keypoints": keypoints.tolist(),
            "keypoints_1096": keypoints_1096.tolist(),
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
    input_dir = "E:/Github/pose/CAD/STLs Raw/"
    output_dir = "E:/Github/pose/CAD/STLs Raw/"
    num_generations_per_sample = 1  # how many random samples to generate per single STL mesh file.
    target_size = calc_volume_size(1936)  # generated volume size
    # datetime and commit hash are written into metadata for data lineage/provenance.
    date_time: str = datetime.now().strftime("%d-%m-%Y_%H:%M:%S")
    commit_hash: str = git.Repo(search_parent_directories=True).head.object.hexsha

    generate_sample_partial = partial(generate_sample, target_size=target_size, input_dir=input_dir,
                                      output_dir=output_dir, date_time=date_time, commit_hash=commit_hash)

    # Generate one sample
    generate_sample_partial(os.path.join(input_dir, "w30_f50.STL"), 0)

    # Generate samples for every file in the input directory
    # uid = 0
    # for filename in tqdm(os.listdir(input_dir)):
    #     for _ in range(num_generations_per_sample):
    #         generate_sample_partial(filename, uid)
    #         uid += 1

    # Generate <N> samples for random files in the input directory
    # for uid in tqdm(range(1000)):
    #     filename = f"w{np.random.randint(0, 90)}_f{np.random.randint(0, 60)}.STL"
    #     generate_sample_partial(filename, uid)
    #     uid += 1

    # Generate samples using multiprocessing
    # import multiprocessing
    #
    # num_cores = 8 # multiprocessing.cpu_count()
    # print(f"Using {num_cores} cores.")
    #
    # start = 0 # 4756
    # files = os.listdir(input_dir)
    # uids = list(range(len(files)))
    # files, uids = files[start:], uids[start:]
    # with multiprocessing.Pool(num_cores) as pool:
    #     pool.starmap(generate_sample_partial, zip(files, uids))
    #
    # # Generate samples that are missing (e.g. in case of multithreading restarting)
    # files = os.listdir(input_dir)
    # uids = list(range(len(files)))
    # present_files = os.listdir(output_dir)
    # for i in range(len(files)):
    #     if f"{uids[i]}.npy" not in present_files:
    #         generate_sample_partial(files[i], uids[i])
    #         print(f"Generated {uids[i]}")

    # Check if all metadata files are valid, delete otherwise
    print(len(os.listdir(input_dir)) * 3)
    print(len(os.listdir(output_dir)))
    for filename in tqdm(os.listdir(output_dir)):
        if filename.endswith(".json"):
            try:
                _ = np.load(os.path.join(output_dir, filename.replace(".json", ".npy")))
                _ = o3d.io.read_triangle_mesh(os.path.join(output_dir, filename.replace(".json", ".STL")))
                with open(os.path.join(output_dir, filename)) as f:
                    metadata = json.load(f)
                    _ = np.array(metadata["keypoints"])
                    _ = np.array(metadata["volume_size"])
            except:
                print(f"Deleting {filename}")
                os.remove(os.path.join(output_dir, filename))
                os.remove(os.path.join(output_dir, filename.split(".")[0] + ".npy"))
                os.remove(os.path.join(output_dir, filename.split(".")[0] + ".STL"))

    # out_files = os.listdir(output_dir)
    # for filename in os.listdir("C:/Data/OCT/STLs V3"):
    #     if filename not in out_files:
    #         print(f"Missing {filename}")