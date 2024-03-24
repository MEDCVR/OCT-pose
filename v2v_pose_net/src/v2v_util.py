import numpy as np
import torch


# TODO: do we really need center offset in generate_heatmap and extract_coord_from_output?
#  Update: Yes, we need it. In fact, we should consider discretizing keypoints when converting from STL
def generate_heatmap(keypoint_coordinates, input_size, pool_factor, std):
    """
    Generate heatmap for keypoint coordinates using a Gaussian blob.
    :param keypoint_coordinates: ndarray [N, 3] keypoint coordinates
    :param input_size: int|tuple(int, int, int)|ndarray(int, int, int) input volume size
    :param pool_factor: int determines how the output heatmap size is different from the input volume size
    (e.g. if input volume size is 88x88x88 and pool factor is 2, then the heatmap will be 44x44x44)
    :param std: used in the Gaussian function to control the spread of the heatmap around each keypoint.
    A smaller std value will result in a more concentrated heatmap around the keypoints, while
    a larger std value will spread the heatmap more widely.
    :return heatmap of size input_size // pool_factor normalized in range [0, 1].
    """
    if isinstance(input_size, int):
        input_size = (input_size, input_size, input_size)
    if isinstance(input_size, tuple) or isinstance(input_size, list):
        input_size = np.array(input_size)

    output_size = input_size // pool_factor
    keypoint_coordinates = keypoint_coordinates / pool_factor

    heatmap = np.zeros((keypoint_coordinates.shape[0], output_size[0], output_size[1], output_size[2]))

    # noinspection PyTypeChecker
    d3output_x, d3output_y, d3output_z = np.meshgrid(
        np.arange(output_size[0]), np.arange(output_size[1]), np.arange(output_size[2]), indexing='ij')

    center_offset = 0.5  # use center of cell
    for i in range(keypoint_coordinates.shape[0]):
        xi, yi, zi = keypoint_coordinates[i]
        assert 0 <= xi < output_size[0] and 0 <= yi < output_size[1] and 0 <= zi < output_size[2]
        heatmap[i] = np.exp(-(
                np.power((d3output_x + center_offset - xi) / std, 2) / 2 +
                np.power((d3output_y + center_offset - yi) / std, 2) / 2 +
                np.power((d3output_z + center_offset - zi) / std, 2) / 2
        ))

    return heatmap


def point_to_box_coords(point):
    """
    Given a point, creates a box (cube) of size 1x1x1 that starts at the point (has the point as its origin)
    point: (K, 3)
    return: (K, 8, 3), eight box vertices coords
    """
    box_grid = np.meshgrid([0, 1], [0, 1], [0, 1], indexing='ij')
    box_grid = np.array(box_grid).reshape((3, 8)).transpose()

    box_coords = np.floor(point).reshape((-1, 1, 3)) + box_grid

    return box_coords


def probabilities_for_box_coords(point, box_coords):
    """
    During discretization, the coordinates lose precision, e.g. 4.5 is truncated to 4. This function creates a
    probability distribution over the 8 vertices of the box, where the probability is higher for the vertices
    that are closer to the original point. The box_coords were created by applying floor and ceiling to the
    point coords. And then, the box_coords are filled with probabilities by using linear interpolation.
    point: (K, 3)
    box_coord: (K, 8, 3)
    return: (K, 8) probabilities for each vertex
    """
    box_diff = box_coords - point.reshape((-1, 1, 3))
    weight = np.maximum(0, 1 - np.abs(box_diff))
    prob = weight[:, :, 0] * weight[:, :, 1] * weight[:, :, 2]

    norm = np.sum(prob, axis=1, keepdims=True)
    norm[norm <= 0] = 1.0  # avoid zero
    prob = prob / norm

    return prob


def generate_heatmap_onehot(keypoint_coordinates, input_size, pool_factor):
    """
    Generate heatmap for keypoint coordinates
    During discretization, the coordinates lose precision, e.g. 4.5 is truncated to 4. To mitigate this issue,
    the function creates a heatmap where the voxels closest to the original point have a probability distribution.
    Oversimplified 1D Example. Assume the input size is 5. Assume the target coordinate is 3.9.
    Then the heatmap is [0, 0, 0, 0.1, 0.9].

    :param keypoint_coordinates: ndarray [N, 3] keypoint coordinates
    :param input_size: int|tuple(int, int, int)|ndarray(int, int, int) input volume size
    :param pool_factor: int determines how the output heatmap size is different from the input volume size
    (e.g. if input volume size is 88x88x88 and pool factor is 2, then the heatmap will be 44x44x44)
    :return heatmap of size input_size // pool_factor normalized in range [0, 1].
    """
    if isinstance(input_size, int):
        input_size = (input_size, input_size, input_size)
    if isinstance(input_size, tuple) or isinstance(input_size, list):
        input_size = np.array(input_size)

    output_size = input_size // pool_factor
    keypoint_coordinates = keypoint_coordinates / pool_factor

    box_coords = point_to_box_coords(keypoint_coordinates)  # (K, 8, 3)
    box_probabilities = probabilities_for_box_coords(keypoint_coordinates, box_coords)  # (K, 8)
    box_coords = box_coords.astype(np.int32)

    heatmap = np.zeros((keypoint_coordinates.shape[0], output_size[0], output_size[1], output_size[2]))
    for i in range(keypoint_coordinates.shape[0]):
        heatmap[i][box_coords[i, :, 0], box_coords[i, :, 1], box_coords[i, :, 2]] = box_probabilities[i]

    return heatmap


def extract_coord_from_output(output, pool_factor, center=True):
    """
    Extracts discrete coordinates from the output of the network by taking the maximum
    value in each channel (keypoint) of the heatmap.
    :param output: shape (batch, jointNum, volumeSize, volumeSize, volumeSize)
    :param pool_factor: int determines how output heatmap size is different from the input volume size
    (e.g. if volume is 88x88x88 and heatmap is 44x44x44, then pool_factor is 2)
    :param center: if True, add 0.5, default is true
    return: shape (batch, jointNum, 3)
    """
    assert len(output.shape) >= 3
    volume_size = output.shape[-3:]

    output_rs = output.reshape(-1, np.prod(volume_size))
    max_index = np.unravel_index(np.argmax(output_rs, axis=1), volume_size)
    max_index = np.array(max_index).T

    xyz_output = max_index.reshape([*output.shape[:-3], 3])

    # Note discrete coord can represent real range [coord, coord+1), see function scattering()
    # So, move coord to range center for better fittness
    if center:
        xyz_output = xyz_output + 0.5

    xyz_output *= pool_factor

    return xyz_output


class TensorDict(dict):
    def to(self, device, dtype):
        for key, value in self.items():
            if isinstance(value, torch.Tensor):
                self[key] = value.to(device, dtype)
            else:
                raise ValueError(f"Value of key {key} is not a tensor")
        return self


if __name__ == '__main__':
    from utils.visualize_synthetic_OCT import visualize_volume
    from datasets.stl_keypoints_dataset import STLKeypointsDataset

    input_size = 88

    ds = STLKeypointsDataset(root_dir="C:/Data/OCT/STLs", size=input_size, resize_to_cube=True)
    volume, keypoints, extra = ds[0]

    # heatmap = generate_heatmap(keypoints, input_size=input_size, pool_factor=1, std=1.7)
    heatmap = generate_heatmap_onehot(keypoints, input_size=input_size, pool_factor=1)

    visualize_volume(volume, keypoints=keypoints, heatmaps=heatmap, point_3d_mode="point")
