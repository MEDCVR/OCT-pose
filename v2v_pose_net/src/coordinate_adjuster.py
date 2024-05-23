import numpy as np


class CoordinateAdjuster:
    """
    The need for this class arises from the following: assume the network can predict coordinates in the range [0, 100].
    However, the ground truth coordinates are in the range [-25, 125].
    One possible solution would be to increase the output range of the network. In case of V2V model, this can be done
    by nn.Upsample (interpolation) or nn.ConvTranspose3d. nn.Upsample does not have learnable parameters, so it only
    adds computational complexity without improving the network's modeling capacity. nn.ConvTranspose3d has learnable
    parameters, but it is only possible to increase the output range by an integer factor (e.g. 2). In the example above,
    we only need to increase the output size by 1.5. Thus, increasing it by 2.0 would be a waste of resources.
    This class introduces an alternative approach - scale and shift the coordinates. Building on the example above,
    this class will shift the coordinates by 25, making the range [0, 150]. Then, it will scale the coordinates by 2/3,
    making the range [0, 100]. At the same time, the network remains unchanged, predicting coordinates in the range
    [0, 100]. The predicted coordinates are scaled by 3/2 and then shifted by -25, resulting in the range [-25, 125].
    Therefore, this class effectively increases the output range of the network without adding computational complexity
    while being fully differentiable.
    """
    def __init__(self, input_size: int | tuple[int, int, int] | np.ndarray, scale_factor: float, shift: float = None):
        """
        :param input_size: size of the input volume
        :param scale_factor: A scaling factor applied to adjust the range of predicted coordinates. For instance, if the
        network predicts coordinates in the range [0, 100], but the ground truth coordinates span a wider range, such as
        [-25, 125], the scale_factor should be 1.5 (or 3/2). The predicted coordinates will be scaled by scale_factor
        and shifted by -25, resulting in the range [-25, 125].
        :param shift (optional): A shift applied to adjust the range of predicted coordinates. If None, the shift is
        calculated as (output_size - input_size) / 2.
        """
        input_size = (input_size, input_size, input_size) if isinstance(input_size, int) else input_size

        self.input_size = np.array(input_size, dtype=np.float32)
        self.scale_factor = scale_factor
        self.output_size = self.input_size * scale_factor
        self.shift = (self.output_size - self.input_size) / 2 if shift is None else shift

    def squeeze(self, x):
        return (x + self.shift) / self.scale_factor

    def unsqueeze(self, y):
        out = y * self.scale_factor
        out[..., -3] -= self.shift[-3]
        out[..., -2] -= self.shift[-2]
        out[..., -1] -= self.shift[-1]
        return out
        # return y * self.scale_factor - shift


if __name__ == '__main__':
    # Test information loss
    scale_factor = 3 / 2
    arr = np.arange(0, 20, 1)
    print(arr)
    arr = np.round(arr * scale_factor).astype(np.int32)
    arr = np.round(arr / scale_factor).astype(np.int32)
    print(arr)

    # Test CoordinateAdjuster
    coordinate_adjuster = CoordinateAdjuster(10, 3 / 2)
    print(coordinate_adjuster.output_size)
    print(coordinate_adjuster.shift)

    coordinate_adjuster_no_op = CoordinateAdjuster(10, 1)
    print(coordinate_adjuster_no_op.output_size)
    print(coordinate_adjuster_no_op.shift)

    x = np.arange(10)[:, np.newaxis].repeat(3, axis=1).astype(np.float32)
    y = coordinate_adjuster.squeeze(x)
    x_out = coordinate_adjuster.unsqueeze(np.round(y))
    print(x[:, 0])
    print(x_out[:, 0])

    x = np.arange(10)[:, np.newaxis].repeat(3, axis=1).astype(np.float32)
    y = coordinate_adjuster_no_op.squeeze(x)
    x_out = coordinate_adjuster_no_op.unsqueeze(np.round(y))
    print(x[:, 0])
    print(x_out[:, 0])
