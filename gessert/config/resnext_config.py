from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ResNeXtConfig:
    # Defines number of modules and blocks per module
    ResNeXt3D_Size: np.ndarray = np.array([4, 5])
    # Defines the stride that is used at the beginning of each module
    ResNeXt3D_Stride: np.ndarray = np.array([2, 2])
    # Defines the base number of feature maps
    ResNeXt3D_FM: int = 64
    # Defines the base number of feature maps for the bottleneck
    ResNeXt3D_Red_FM: int = 12
    # Cardinality, see paper for details
    cardinality: int = 16
