# Point Cloud Model Estimation
These are the instructions for running the 4 models that I have investigated for comparison. These four models are:
* PointNet++ - regression
* PointNet++ - heatmap 
* MedNet3D - heatmap
* Modified - MedNet3d 

## If you want to use sim data
The instructions below are for training with real data. If you want to train with STL/CAD model data instead, follow the same instructions but change line 80 in train.py to:
`dataset = STLKeypointsDataset(config.sim_data_dir, size=(29, 1153, 1937))`
The size is the original size of the 28 slice data +1 voxel in each axis. This will for some reason give us the same dimension as a raw 28 slice volume, so (28, 1152, 1936). The different transform functions for each volume should then process the data as normal. 

## MedNet3D 
This paper was originally developed for segmentation and classification of medical images. Because of this, it comes with pre-trained weights, which could boost training for us (I have not yet tried this out though). The segmentation model can be used to generate heatmaps instead, which is what I have tried out.

Link to paper: https://arxiv.org/pdf/1904.00625 \
Link to their GitHub: https://github.com/Tencent/MedicalNet 

Note on pre-trained weights: I now implemented a function to load the pretrained weights for the feature extractor of MedNet3D, provided by the authors of the model. Using transfer learning is almost guaranteed to improve things over not using it, so I'd suggest giving it a go. The pretrained weights are available on their GitHub.

### How to run: 
1. in pointcloud.train.py, scroll down to lines 102 and 104. Change these to:
`partial(trans.transform_MedNet, config=config, augmentations=augmentations, cube=True/False)`
after each equals sign. Change cube to True if you want the volume to be cube shaped (56, 56, 56) or false if not (28, 104, 112).

2. Change line 139 of the same file to: 
`model = MedNet.resnetxx(sample_input_D=32, sample_input_H=104, sample_input_W=112, num_seg_classes=6).to(config.device)`,
xx is a number such as 18, 34, 50, 101 etc (so the number of ResNet layers). If your input volume is a cube, set input_D, input_H etc all to 56. The deeper the model, the more complex features it could learn, but also the more data hungry it is. All models run in real time. You can try out any model you want, but I'd recommend trying one from somewhere in the middle first (34, 50). 

3. In pointcloud.config.py change the paths for `data_root`, `label_root` and `output_dir` in lines 90, 92 & 94. Thse are the paths to the data and labels on your computer. `output_dir` is a folder where the loss plot is saved to after training. In addition, change `checkpoint_dir` in line 111 to a folder where you want your checkpoints saved. 

4. Also in config.py change `checkpoint_interval` in line 116 to how often you'd like checkpoints to be saved. For instance, if you want to save a checkpoint every 10th epoch, change this to 10. 

5. Still in config.py, adjust the training hyperparameters in lines 118-122. My recommendations for these are: \
`epochs = 400` (You may need fewer than this, since you have more data) \
`batch_size = 2` (could try higher too) \
`lr = 1e-5` (learning rate) \
`val_split = 0.1` (Amount of data to put in valid set) \
`weight_decay = 1e-3` 

6. In line 138, `use load_backbone_weights()` to load pretrained weights for MedNets feature extractor. Adjust `saved_model_path` above to the path where you saved a pretrained mednet model (available on their GitHub).

7. (Optional) In train.py, change line 135 to: 
`scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer=optimizer, milestones=[200, 300], gamma=0.1)`
This reduces the learning rate by a factor of 0.1 at epochs 200 & 300 (indicated by milestones). You can play around with this a bit, for instance setting gamma=0.5 instead, or changing at which epoch to reduce the learning rate. 

8. Run the train.py file. You should see training begin in the form of a progress bar. 

## MedNet3D Modified
The original MedNet only has one deconvolutional layer. I changed this to 3 deconvolutional layers, since this
might help learn the heatmap better, and produces an output with the same shape as the input. Note that this means that you can no longer use any pretrained weights by the original authors. This model did show promise when training on the ISMR data (moreso than the others), so I would recommend trying it out. 

### How to run: 
1. in pointcloud.train.py, scroll down to lines 102 and 104. Change these to:
`partial(trans.transform_MedNet_modified, config=config, augmentations=augmentations, cube=True/False)`
after each equals sign. Change cube to True if you want the volume to be cube shaped (56, 56, 56) or false if not (28, 104, 112).

2. Change line 139 of the same file to: 
`model = MedNetMod.resnetxx(sample_input_D=32, sample_input_H=104, sample_input_W=112, num_seg_classes=6).to(config.device)`. If your input volume is a cube, set input_D, input_H etc all to 56.
xx is a number such as 18, 34, 50, 101 etc (so the number of ResNet layers).  The deeper the model, the more complex features it could learn, but also the more data hungry it is. All models run in real time. You can try out any model you want, but I'd recommend trying one from somewhere in the middle first (34, 50). 

3. In pointcloud.config.py change the paths for `data_root`, `label_root` and `output_dir` in lines 90, 92 & 94. Thse are the paths to the data and labels on your computer. `output_dir` is a folder where the loss plot is saved to after training. In addition, change `checkpoint_dir` in line 111 to a folder where you want your checkpoints saved. 

4. Also in config.py change `checkpoint_interval` in line 116 to how often you'd like checkpoints to be saved. For instance, if you want to save a checkpoint every 10th epoch, change this to 10. 

5. Still in config.py, adjust the training hyperparameters in lines 118-122. My recommendations for these are: \
`epochs = 400` (Since you will be training with more data, you may need fewer epochs) \
`batch_size = 2` (could try higher too) \
`lr = 1e-5` (learning rate) \
`val_split = 0.1` (Amount of data to put in valid set) \
`weight_decay = 1e-3` 

6. In line 138, `use load_backbone_weights()` to load pretrained weights for MedNets feature extractor. Adjust `saved_model_path` above to the path where you saved a pretrained mednet model (available on their GitHub).

7. If you want to visualize the volume and it's heatmaps, uncomment line 119 in train.py

8. (Optional) In train.py, change line 135 to: 
`scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer=optimizer, milestones=[200, 400], gamma=0.1)`
This reduces the learning rate by a factor of 0.1 at epochs 200 & 400 (indicated by milestones). You can play around with this a bit, for instance setting gamma=0.5 instead, or changing at which epoch to reduce the learning rate. 

9. Run the train.py file. You should see training begin in the form of a progress bar. 


## PointNet++ Regression
PointNet++ was originally designed for classification and segmentation. Here, we take the classification model and remove the softmax at the end. This effectively makes it suitable for regression instead. Using this model, we can either regress the keypoints (as a vector containing keypoint coordinates [x_0,y_0,z_0,x_1,y_1,...]), or regress the pose directly as [x,y,z,rx,ry,rz,theta1,theta2]. Note that this model is not fast enough to be realtime, so it won't be suitable for our application regardless of accuracy. However, it could still be nice to try out for comparison. 

Link to Paper: https://arxiv.org/pdf/1706.02413 \
Link to PyTorch implementation: https://github.com/charlesq34/pointnet2 

### How to run the model
1. in pointcloud.train.py, scroll down to lines 102 and 104. Change these to:
`partial(trans.transform_PointNet_regression, config=config, augmentations=augmentations, regress_pose_directly=False)`
Set `regress_pose_directly` to true if you want to train the model to regress the pose vector [x,y,z,rx,ry,rz,theta1,theta2]. If `regress_pose_directly` is False, the model will regress keypoint coordinates instead.

2. Change line 139 of the same file to: 
`model = PointNet2Class(num_class=18, normal_channel=False)`, \
if you are regressing keypoints and: \
`model = PointNet2Class(num_class=8, normal_channel=False)` \
if you are regressing the pose directly. 

3. In pointcloud.config.py change the paths for `data_root`, `label_root` and `output_dir` in lines 90, 92 & 94. Thse are the paths to the data and labels on your computer. `output_dir` is a folder where the loss plot is saved to after training. In addition, change `checkpoint_dir` in line 111 to a folder where you want your checkpoints saved. 

4. Also in config.py change `checkpoint_interval` in line 116 to how often you'd like checkpoints to be saved. For instance, if you want to save a checkpoint every 10th epoch, change this to 10. 

5. Still in config.py, adjust the training hyperparameters in lines 118-122. My recommendations for these are: \
`epochs = 50` (or higher. Check after what epoch the loss plateaus) \
`batch_size = 16`  \
`lr = 1e-3` (learning rate) \
`val_split = 0.1` (Amount of data to put in valid set) \
`weight_decay = 1e-3` 

6. If you want to visualize the point cloud, uncomment line 117 in train.py

7. Run the train.py file. You should see training begin in the form of a progress bar. 

## PointNet++ Heatmap
Similar to how v2v and MedNet use heatmaps to estimate keypoints, there is a similar approach to do so with point clouds that I've been following from a paper. This approach simply takes a point cloud model meant for segmentation and trains it to generate a heatmap instead (note that heatmaps work a bit differently for point cloud than for voxel models.) This approach is too slow, and I couldn't get any half decent results from it. However, you can still try it out and see if you can get it to work. It's an interesting idea. 

Link to the "heatmaps for pointclouds" paper: https://openaccess.thecvf.com/content_ECCV_2018/papers/Liuhao_Ge_Point-to-Point_Regression_PointNet_ECCV_2018_paper.pdf 

### How to run the model: 
1. in pointcloud.train.py, scroll down to lines 102 and 104. Change these to:
`partial(trans.transform_PointNet_heatmaps, config=config, augmentations=augmentations)`

2. Change line 139 of the same file to: 
`model = PointNet2Seg(num_classes=6, num_input_features=3)`, \

3. In pointcloud.config.py change the paths for `data_root`, `label_root` and `output_dir` in lines 90, 92 & 94. Thse are the paths to the data and labels on your computer. `output_dir` is a folder where the loss plot is saved to after training. In addition, change `checkpoint_dir` in line 111 to a folder where you want your checkpoints saved. 

4. Also in config.py change `checkpoint_interval` in line 116 to how often you'd like checkpoints to be saved. For instance, if you want to save a checkpoint every 10th epoch, change this to 10. 

5. Still in config.py, adjust the training hyperparameters in lines 118-122. My recommendations for these are: \
`epochs = 100` (or higher. Check after what epoch the loss plateaus) \
`batch_size = 16`  \
`lr = 1e-4` (not sure about the learning rate here, try different ones) \
`val_split = 0.1` (Amount of data to put in valid set) \
`weight_decay = 1e-3` 

6. If you want to visualize the point cloud, the heatmap, and keypoint vector fields, uncomment line 118 in train.py. By changing `keypoint_num`, you can change which keypoint you are viewing. 

7. Run the train.py file. You should see training begin in the form of a progress bar. 

