import numpy as np
from stl import mesh
import stltovoxel


def convert_keypoints_from_stl_to_volume(input_file_path, keypoints,
                                         resolution=100, voxel_size=None, parallel=False):
    """
    Convert keypoint coordinates from STL to voxel space.
    Note that this conversion will 'corrupt' the created volume, therefore, if you want to convert STL to volume,
    make a separate call to convert_stl_to_volume.
    Details: the conversion procedure is rather rough and could use some major improvement. The idea is to create a
    fake triangle from every keypoint coordinate. Then you can treat every triangle as a separate mesh and convert it
    to a voxel volume. In the resulting volume, every mesh is assigned a unique integer value. np.argwhere(vol == i)
    will return all voxel coordinates of the i-th mesh. By leveraging this, we can obtain the keypoint coordinate
    in the voxel volume. The reason why the volume becomes 'corrupt' is that the keypoint meshes are also added into
    the resulting volume, and it's not possible to remove them (as they may overlap with the STL mesh).
    """
    meshes = []

    mesh_obj = mesh.Mesh.from_file(input_file_path)
    org_mesh = np.hstack((mesh_obj.v0[:, np.newaxis], mesh_obj.v1[:, np.newaxis], mesh_obj.v2[:, np.newaxis]))
    meshes.append(org_mesh)

    for keypoint in keypoints:
        # Keypoint mesh creation by creating a fake triangle. This part can be greatly improved.
        coord1 = keypoint.copy()
        coord2 = keypoint.copy()
        coord3 = keypoint.copy()
        coord1[0] -= 1
        coord2[1] -= 1
        coord3[2] -= 1

        coord4 = keypoint.copy()
        coord5 = keypoint.copy()
        coord6 = keypoint.copy()
        coord4[0] -= 1
        coord5[1] -= 1
        coord6[2] -= 1

        meshes.append(np.array([[coord1, coord2, coord3], [coord4, coord5, coord6]], dtype=np.float32))

    vol, scale, shift = stltovoxel.convert_meshes(meshes, resolution, voxel_size, parallel)

    keypoints_volume = []
    for i in range(2, 2 + len(keypoints)):  # 0 is background, 1 is the STL mesh, 2 and onwards are the keypoints meshes
        keypoint_voxels_coords = np.argwhere(vol == i)
        keypoint_coord = np.mean(keypoint_voxels_coords, axis=0)
        keypoints_volume.append(keypoint_coord)
    keypoints_volume = np.array(keypoints_volume)

    # Fake triangle creation introduces some offset which we need to correct
    keypoints_volume = keypoints_volume + np.array([-1, 0, 3])

    return keypoints_volume


def convert_stl_to_volume(input_file_path, resolution=100, voxel_size=None, parallel=False):
    """
    Convert STL to voxel volume. @see stltovoxel.convert_files for the original implementation.
    """
    meshes = []

    mesh_obj = mesh.Mesh.from_file(input_file_path)
    org_mesh = np.hstack((mesh_obj.v0[:, np.newaxis], mesh_obj.v1[:, np.newaxis], mesh_obj.v2[:, np.newaxis]))
    meshes.append(org_mesh)

    vol, scale, shift = stltovoxel.convert_meshes(meshes, resolution, voxel_size, parallel)

    return vol.astype(np.uint8)


if __name__ == "__main__":
    from keypoints.keypoint_model import get_keypoints
    from utils.visualize_synthetic_OCT import visualize_volume

    filepath = 'C:/Data/SolidWorks/Fake Magbot 3DP/STLs/FrameA1.STL'

    gripper_origin = [0.75, 2.5, 1.5]
    keypoints = get_keypoints(10, 10)
    keypoints[:, 1] *= -1
    keypoints = keypoints + np.array(gripper_origin)

    keypoints = convert_keypoints_from_stl_to_volume(filepath, keypoints, resolution=100)
    volume = convert_stl_to_volume(filepath, resolution=100)

    visualize_volume(volume, keypoint_coordinates=keypoints, fake=True, loss_depthwise=False, point_3d_mode="point")
