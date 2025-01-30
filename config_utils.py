from enum import Enum


class ModelZoo(Enum):
    Inception3D = 0
    MedNeXt = 1
    DenseResNet = 2
    ResNeXt3D = 3
    V2VPoseNet = 4
    MIP = 5
    MultiViewMIP = 6
    SparseResNet = 7
    AdaptedVoxelNeXt = 8

class ModelType(Enum):
    Dense = 0
    MIP = 1
    Sparse = 2

class TrainerType(Enum):
    TrainerNormal = 0
    TrainerMIP = 1
    TrainerVoxelNeXt = 2

class EulerEstimation(Enum):
    Off = 0
    ExtraKeypoints = 1
    BaseKeypointInference = 2