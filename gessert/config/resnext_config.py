from dataclasses import dataclass, field

import numpy as np


@dataclass(frozen=True)
class ResNeXtConfig:
    # Defines number of modules and blocks per module
    ResNeXt3D_Size: np.ndarray = field(default_factory=lambda: np.array([4, 5]))
    # Defines the stride that is used at the beginning of each module
    ResNeXt3D_Stride: np.ndarray = field(default_factory=lambda: np.array([2, 2]))
    # Defines the base number of feature maps
    ResNeXt3D_FM: int = 64
    # Defines the base number of feature maps for the bottleneck
    ResNeXt3D_Red_FM: int = 12
    # Cardinality, see paper for details
    cardinality: int = 16
    # Whether to use group convolutions
    use_group_conv: bool = True
