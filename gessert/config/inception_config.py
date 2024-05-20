from dataclasses import dataclass, field

import numpy as np


@dataclass(frozen=True)
class InceptionConfig:
    # Number of normal inception blocks per module
    num_inception_blocks: np.ndarray = field(default_factory=lambda: np.array([3, 4]))
    # Parameters for the initial inception reduction block
    inception_dims: np.ndarray = field(default_factory=lambda: np.array([[30, 64, 64, 64, 64], [40, 86, 86, 86, 86]]))
    # Scale parameter for residual connection inside inception block
    inception_block_scale: float = 0.8
    # Scale parameter for long-range residual connection
    module_scale: float = 0.5
