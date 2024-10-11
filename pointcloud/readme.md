# Point Cloud Model Estimation
These are the instructions for running the 4 models that I have investigated for comparison. These four models are:
* PointNet++ - regression
* PointNet++ - heatmap 
* MedNet3D - heatmap
* Modified - MedNet3d 


## PointNet++ Regression
PointNet++ was originally designed for classification and segmentation. Here, we take the classification model and remove the softmax at the end. This effectively makes it suitable for regression instead. 

Link to Paper: https://arxiv.org/pdf/1706.02413 \
Link to PyTorch implementation: https://github.com/charlesq34/pointnet2 

### How to run the model
