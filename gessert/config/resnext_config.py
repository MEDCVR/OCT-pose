from gessert.config.base_config import BaseConfig


class ResNeXtConfig(BaseConfig):
    # Defines number of modules and blocks per module
    ResNeXt3D_Size = [4, 5]
    # Defines the stride that is used at the beginning of each module
    ResNeXt3D_Stride = [2, 2]
    # Defines the base number of feature maps
    ResNeXt3D_FM = 64
    # Defines the base number of feature maps for the bottleneck
    ResNeXt3D_Red_FM = 12
    # Cardinality, see paper for details
    cardinality = 16
