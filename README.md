# Real-time Pose Estimation of a Surgical Tool using Optical Coherence Tomography

## Project Structure

```
pose/
├── config.py              # Main configuration (model configs + training settings)
├── config_utils.py        # Enum definitions for ModelZoo, ModelType, etc.
├── train.py               # Main training script
├── test.py                # Main testing/evaluation script
├── train.sh               # SLURM training script with Apptainer
├── annotation/            # Data annotation tools
├── datasets/              # Dataset loaders
├── keypoints/             # Keypoint calculations and models
├── lib/                   # Core utilities (transforms, metrics, solver)
├── models/                # Model architectures (dense and sparse)
├── train_utils/           # Training utilities and configs
├── test_utils/            # Testing/inference utilities
├── utils/                 # General utilities (augmentation, visualization)
└── v2v_pose_net/          # V2V-PoseNet implementation
```

## Setup

### Using Apptainer Container (Recommended)
```bash
apptainer exec --nv minkowski-models.sif python train.py
```

### Manual Setup
```bash
conda create --name pose python=3.12
conda activate pose
pip install -r requirements.txt
```

### Logging
We use [Weights & Biases](https://wandb.ai/home) for logging. Run `wandb login` to configure.

## Data Annotation

The `annotation/` folder contains Mayavi-based desktop tools for annotating OCT volumes.

### Bounding Box Annotation
Annotate 3D bounding boxes around the gripper in OCT volumes:
```python
from annotation.bounding_boxes_annotation import Visualization

viz = Visualization(
    data_path="/path/to/volume.npy",
    label_path="/path/to/labels/",
    downsample=False,
    is_28_slices=True
)
viz.configure_traits()  # Opens the GUI
```

### Keypoint Annotation
Annotate keypoints on the gripper for pose estimation:
```python
from annotation.keypoints_annotation import Visualization

viz = Visualization(
    data_path="/path/to/volume.npy",
    label_path="/path/to/labels/"
)
viz.configure_traits()  # Opens the GUI
```

**Requirements:** Mayavi, TraitsUI (GUI toolkit for 3D visualization)

**Output:** Annotations are saved as JSON files in the `label_path` directory with the same name as the input volume.

## Training

### Configuration
Edit `config.py` to set:
- Model type (`ModelZoo.Inception3D`, `ModelZoo.MultiViewMIP`, etc.)
- Data paths (`train_root`, `val_root`)
- Hyperparameters (learning rate, batch size, epochs)

### Available Models
| Model | Type | Config Enum |
|-------|------|-------------|
| Inception3D | Dense | `ModelZoo.Inception3D` |
| ResNeXt3D | Dense | `ModelZoo.ResNeXt` |
| MedNeXt | Dense | `ModelZoo.MedNeXt` |
| V2V-PoseNet | Dense | `ModelZoo.V2VPoseNet` |
| MultiView MIP | MIP | `ModelZoo.MultiViewMIP` |
| Sparse ResNet | Sparse | `ModelZoo.SparseResNet` |
| VoxelNeXtOCT | Sparse | `ModelZoo.AdaptedVoxelNeXt` |

### Run Training
```bash
# Local
python train.py --model AdaptedVoxelNeXt

# SLURM cluster
sbatch train.sh

# Testing
sbatch train.sh --test
```

### Successful Runs
See the [WandB report](https://wandb.ai/iron-anton/Pose%20Estimation%20using%20OCT%20ICRA%202025/reports/Real-time-Pose-Estimation-of-a-Surgical-Tool-using-Optical-Coherence-Tomography--Vmlldzo4MjMwNjIz) for training configurations and results.

## OCT Data Format

| Dimension | Full Volume | Preview Volume | Spacing |
|-----------|-------------|----------------|---------|
| Depth (B-scans) | 1096 | 28 | 15.9 µm |
| Width (A-scans) | 1936 | 1936 | 13.5 µm |
| Height (axial) | 1152 | 1152 | 9.4 µm |

- Full OCT shape: `(1, 1096, 1936, 1152)`
- Preview OCT shape: `(1, 28, 1936, 1152)` - 28 evenly spaced B-scans
- Voxel size: `(15.9, 13.5, 9.4) µm`