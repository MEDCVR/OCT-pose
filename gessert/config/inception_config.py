import numpy as np

from gessert.config.base_config import BaseConfig


class InceptionConfig(BaseConfig):
    # Number of normal inception blocks per module
    num_inception_blocks = np.array([3, 4])
    # Parameters for the initial inception reduction block
    inception_dims = np.array([[30, 64, 64, 64, 64], [40, 86, 86, 86, 86]])
    # Scale parameter for residual connection inside inception block
    inception_block_scale = 0.8
    # Scale parameter for long-range residual connection
    module_scale = 0.5
