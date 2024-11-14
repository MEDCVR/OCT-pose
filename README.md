# Real-time Pose Estimation of a Surgical Tool using Optical Coherence Tomography  
  
## Project Structure  
- annotation  
    - `bounding_boxes_annotation.py` and `keypoints_annotation.py` launch a desktop application used to annotate data  
    - `util.py` contains `load_npy`, which is used by the previous two to load the volume  
    - `annotation_comparison.py` is a script used to compare annotations made by different people in order to quantitatively estimate the human error in annotations.  
- CAD  
    - "OCT Bounding Box Model" folder contains SolidWorks files for the gripper CAD model  
    - `augmentation_framework.py` is a script to generate a large amount of synthetic data  
- datasets  
    - `real_dataset.py` is used to load real data  
    - `stl_keypoints_dataset_v3.py` is used to load synthetic data  
    - Please do not use other datasets, as they are deprecated  
- keypoints  
  - `keypoint_model.py` contains a script to generate keypoints given theta1 and theta2 angles  
  - `keypoint_calculations.py` contains functions to compute position, orientation, theta1 and theta2 given keypoints. The functions are implemented in PyTorch and are fully differentiable. There is also a NumPy wrapper for convenience.  
- lib  
  - `solver.py` contains boilerplate code for training and evaluation loop  
  - `metrics.py` contains MetricsCalc\<Type> classes used to log batch and epoch metrics statistics  
  - `data_transforms.py` contains essential functions used to transform the data from a dataset to a model training input. These functions are passed to `RealDataset` and `STLKeypointsDatasetV3` during initialization.  
  - `mixup.py` contains mixup augmentation implementation  
- utils  
  - `augmentation.py` contains data augmentation classes like RandomFlip and RandomOcclusion  
  - `preprocessing.py` contains functions that make synthetic data more realistic. The primary function is synthetic_to_real  
  - `util.py` contains many helper functions used throughout the project. Please briefly familiarize yourself with them.  
  - `vis_util.py` contains functions to visualize volume (with/without keypoints), stl mesh, point cloud etc.  
- gessert  
  - `models module` contains model architectures  
  - `config module`  
  - `base_config.py` contains configuration for the specific run  
    - `inception_config.py` contains configuration for the Inception3D network architecture  
    - `resnext_config.py` contains configuration for the ResNeXt3D network architecture  
  - `train.py` is the training script. It is strongly encouraged to read through this file to understand the model creation and training.  
- v2v_pose_net  
  - src  
    - `v2v_model.py` contains V2V model architecture  
    - `v2v_util.py` contains utilities to generate a heatmap or extract the coordinate from a heatmap.  
    - `softargmax.py` contains a differentiable argmax (softargmax) implementation  
    - `loss.py` contains MixedLoss used with softargmax to enable the model to directly optimize for the keypoint coordinates and target metrics (position, orientation, theta1, theta2) instead of heatmaps.  
    - `coordinate_adjuster.py` contains a class that helps to deal with out-of-view keypoints.  
  - `train.py` is the training script. It is strongly encouraged to read through this file to understand the model creation and training.  
  - `demo.py` contains an inference script that runs the given model on the given input and visualizes the predicted and ground truth keypoints.  
  - `config.py` contains configuration for the specific run (more about this later)  
  
## Setup  
  
### Requirements  
```  
conda create --name pose python=3.12  
conda activate pose  
./conda_setup.sh  
```  
  
In case, you are missing some dependencies, please take a look at `requirements.txt` and install them manually.  
  
### Logging  
We are using [Weights & Biases](https://wandb.ai/home) for logging. You need to create an account and set up your API key. You can do this by running `wandb login` in the terminal. For more details, please check out their official documentation.  
  
## Synthetic Data Generation  
`CAD/augmentation_framework.py` is used to generate synthetic data.  
  
First, you need to generate all possible angle combinations using the CAD model. I've already done it, and you can download the mesh files from OneDrive `OCT/OCT ML Estimation/CAD Models/All Angles STLs.zip`.   
  
Next, configure parameters in `augmentation_framework.py` and run the script. It will generate a single sample, which consists of voxel volume, STL mesh, and metadata.json.  
  
It is possible to configure the range of possible positions and rotations. Please take a look at the `find_random_translation_and_rotation` function.   
  
There is also code that can generate samples for every file or random files in the input directory. The code is currently commented out, but it works.   
  
You can generate data sequentially or in parallel. Naturally, parallel generation is faster, however, if you stop it, then some of the samples may end up being 'corrupted'. For example, the script was in the process of generating sample S, but you stopped it right in the middle, so the file is there, but it is invalid. There is code (currently commented out as well) that can check and delete corrupted samples.  
  
Before generating a large amount of data, please use `utils/vis_util.py` to visualize the generated samples to ensure they are correct.  
  
## Training  
First, you need to configure your run using `config.py` (V2V-PoseNet) or `base_config.py` (Gessert et al.) mentioned earlier. Thoroughly read through these config files. If you are unsure what the parameter does, search for its usage.   
  
Edit the config file and specify the model type (Inception3D, ResNeXt3D), data root (where the data is located), hyperparameters (learning rate, batch size, number of epochs), etc.  
  
In addition, edit `config_local.py` located in the project root. For example, we do not log data to wandb (`logging_enabled` variable) for local development.   
  
We primarily use the SLURM cluster to train our models. However, it is also possible to train the models locally.   
  
If you want to train the models locally, just run the `train.py` script.   
  
Otherwise, if you want to train on a SLURM cluster, you need to log in to your cluster, set up the project and finally run `sbatch train.sh` from the root of the project. `train.sh` configures SLURM job and calls `train.py`. Note that you must edit `train.sh` to fix `CONDA_ENV_PATH` and `PYTHONPATH` (they should point to the environment you created during setup). Don't forget to edit the `config_local.py` that was mentioned before.  
  
Before training the model, it is strongly encouraged to visualize at least one sample to ensure it is correct and the keypoints are at the right locations. You can do this locally.  
  
Also, please check out successful training runs in this [report](https://wandb.ai/iron-anton/Pose%20Estimation%20using%20OCT%20ICRA%202025/reports/Real-time-Pose-Estimation-of-a-Surgical-Tool-using-Optical-Coherence-Tomography--Vmlldzo4MjMwNjIz?accessToken=mwp2z5awulg9kca8npumjs1d27d1es02iwzn0dx5cbx83qfdkt12bxfu20nonkq2). Click on the model name on the plot and you will be re-directed to the run page. There, you will be able to find additional details and logged metrics. Navigate to the 'Overview' page. Scrolling down, you can see the 'Config parameters' used for this specific run.  

HINT: You can connect to the remote machine (cluster node) using VS Code, so you can edit your files directly on the remote machine.

## TODO  
- Position Error  
    - Currently logged as a distance between voxels.  
    - It's better to convert the predicted coordinate to the world frame and compute the distance in micrometers.  
- Orientation Error  
    - Currently computed as a Euclidean distance between predicted and target orientation.  
    - It's better to compute the error as the angle difference between predicted and target orientation vectors  
  
## Additional Materials  
  
- The OCT dataset was collected from the OCT machine with shape of ***(1, 1096, 1936, 1152)***.
- But the input to the models will be preview OCT volumes of shape ***(1, 28, 1936, 1152)*** which contains 28 evenly spaced B-scans
    - The 1 refers to intensity values (but the OCT machine can provide phase values too)
    - **1096** is the number of B-scans/Slices (**Depth**) with 15.9 um spacing between them
    - **1936** is the number of A-scans (**WIDTH**) with 13.5 um spacing between them
    - **1152** is the number of pixels in the axial direction with 9.4 um spacing between them (**HEIGHT**)
- The voxel size is therefore ***(15.9, 13.5, 9.4) um***
- During the ISMR paper, we downsampled the OCT volumes for every 7th slice and saved it in a different format 
 thereby creating shape of (165, 277, 157) where it is (Height, Width, Slices/Depth)
![Volume Dimensions Convention](assets/volume_dimensions_convention.jpg)  
![OCT Scanning Procedure](assets/oct_scanning.jpg)  
![Voxel Size (Spacing)](assets/voxel_size.jpg)  
![Keypoints Placement](assets/keypoint_placement.png)