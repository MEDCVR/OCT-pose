import numpy as np
import torch


# TODO: do we really need center offset in generate_heatmap and extract_coord_from_output?
#  Update: Yes, we need it. In fact, we should consider discretizing keypoints when converting from STL
def generate_heatmap(keypoint_coordinates, pool_factor, output_size, std):
    """
    Generate heatmap from keypoint coordinates
    :param keypoint_coordinates: [N, 3] array of keypoint coordinates
    :param pool_factor: int determines how output heatmap size is different from the input volume size
    (e.g. if volume is 88x88x88 and heatmap is 44x44x44, then pool_factor is 2)
    :param output_size: the size of the output heatmap
    :param std: used in the Gaussian function to control the spread of the heatmap around each keypoint.
    A smaller std value will result in a more concentrated heatmap around the keypoints, while
    a larger std value will spread the heatmap more widely.
    :return:
    """
    keypoint_coordinates /= pool_factor

    heatmap = np.zeros((keypoint_coordinates.shape[0], output_size, output_size, output_size))

    d3output_x, d3output_y, d3output_z = np.meshgrid(
        np.arange(output_size), np.arange(output_size), np.arange(output_size), indexing='ij')

    center_offset = 0.5  # use center of cell
    for i in range(keypoint_coordinates.shape[0]):
        xi, yi, zi = keypoint_coordinates[i]
        heatmap[i] = np.exp(-(
                np.power((d3output_x + center_offset - xi) / std, 2) / 2 +
                np.power((d3output_y + center_offset - yi) / std, 2) / 2 +
                np.power((d3output_z + center_offset - zi) / std, 2) / 2
        ))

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
