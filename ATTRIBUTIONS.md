# Attributions
The folllowing file lists all models where some or all code has been copied from other repositories, or where code was re-implemented in Pyton and PyTorch based on original code written in another language and/or deep-learning toolkit.

## V2V PoseNet

The code for this model was written by the present authors but based on the lua code by the original authors. 

- Repository: https://github.com/mks0601/V2V-PoseNet_RELEASE/tree/master
- Paper: Gyeongsik Moon, Ju Yong Chang, Kyoung Mu Lee, *"V2V-PoseNet: Voxel-to-Voxel Prediction Network for Accurate 3D Hand and Human Pose Estimation from a Single Depth Map"*, CVPR, 2018
- License: see original repository
- Local usage: files under `models/dense_models/v2v.py`, `utils/v2v_util.py`
- Modifications: original model written in lua, we re-wrote this in Python

## MedNeXt

The model architecture was copied from the implementation by the original authors. 

- Repository: https://github.com/mic-dkfz/mednext?tab=readme-ov-file
- Paper: Roy, S., Koehler, G., Ulrich, C., Baumgartner, M., Petersen, J., Isensee, F., Jaeger, P.F. & Maier-Hein, K., *"MedNeXt: Transformer-driven Scaling of ConvNets for Medical Image Segmentation."*, MICCAI, 2023
- Earlier Paper: Isensee, F., Jaeger, P. F., Kohl, S. A., Petersen, J., & Maier-Hein, K. H., *"nnU-Net: a self-configuring method for deep learning-based biomedical image segmentation."*, Nature Methods, 2020, pp. 1-9
- License: Apache-2.0 (see original repository)
- Local usage: files under `models/dense_models/mednextv1`
- Modifications: removed final softmax activation function.

## Gessert et al. 

This attribution concerns the Inception3d and ResNeXt3d models. The code for these models was written by the present authors in PyTorch but based on the tensorflow code provided by the original authors.  

- Repository: https://github.com/ngessert/dl_pose_estimation/tree/master
- Paper: Nils Gessert, Matthias Schlüter, Alexander Schlaefer, *"A deep learning approach for pose estimation from volumetric OCT data"*, Medical Image Analysis, Volume 46, 2018, pp. 162-179
- License: MIT-license (see original repository)
- Local usage: files under `models/dense_models/inception3d.py`, `utils/resnext3d.py`
- Modifications: original model written in tensorflow, we re-wrote this in Python.


## VoxelNeXt

The code for VoxelNeXt was copied from the original repository and modified substantially, especially in the head. Please see modifications below for more details and/or refer to our paper.    

- Repository: https://github.com/JIA-Lab-research/VoxelNeXt/tree/master
- Paper: Yukang Chen, Jianhui Liu, Xiangyu Zhang, Xiaojuan Qi, Jiaya Jia, *"VoxelNeXt: Fully Sparse VoxelNet for 3D Object Detection and Tracking"*, CVPR, 2023, pp. 21674-21683
- License: Apache-2.0 License (see original repository)
- Local usage: files under `models/sparse_models/voxelnextOCT.py`
- Modifications: 
    - VFE Layer: This was removed entirely, as its use does not map onto processing OCT images.
    - Backbone: Most code is unchanged from original implementation, except `bev_out()` is now only used if user selects `use_bev` in settings. `conv_out` and `shared_conv` have been modified to `conv_out3d` and `shared_conv3d` to process 3d data if `use_bev` is not selected. 
    - Head: The `SeperateHead()` class was copied from the original authors and is used as the final NN layer. We have written our own head class, `VoxelNeXtHead`, to better support data processing steps for our redesigned model.


