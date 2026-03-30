#!/bin/bash
#SBATCH --job-name=pose_train
#SBATCH --nodes=1
#SBATCH --gpus-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=10
#SBATCH --time=45:00:00
#SBATCH --account=robotics
#SBATCH --output=model_%j.out

# ==============================================================================
# Pose Estimation Training Script
# ==============================================================================
# This script runs training inside the Apptainer container with GPU support.
#
# Usage:
#   sbatch train.sh                    # Train with default settings
#   sbatch train.sh --test             # Run testing instead of training
#
# Before running:
#   1. Set WANDB_API_KEY environment variable or run 'wandb login' in container
#   2. Modify MODEL_ARGS below to change model configuration
# ==============================================================================

# --- Configuration -----------------------------------------------------------
# Modify these variables to change training settings

# Model arguments (passed to train.py)
MODEL_ARGS="--model AdaptedVoxelNeXt"

# Container and data paths
CONTAINER_PATH="/scratch/polnirma/pose-estimation/minkowski-models.sif"
DATA_ROOT="/scratch/polnirma/pose-estimation"

# --- Environment Setup -------------------------------------------------------
export LC_ALL=C
export LANG=C
export WANDB_DIR=/scratch/polnirma/

module purge
module load apptainer
module load cuda11.8/toolkit/11.8.0

# Resolve CUDA path
export CUDA_HOME=/usr/local/cuda
export PATH=$CUDA_HOME/bin:$PATH
export LD_LIBRARY_PATH=$CUDA_HOME/lib64:$LD_LIBRARY_PATH
CUDA_PATH=$(readlink -f $CUDA_HOME)

# Verify CUDA setup
if [ ! -d "$CUDA_PATH" ]; then
    echo "Error: CUDA directory not found: $CUDA_PATH"
    exit 1
fi
echo "Using CUDA: $CUDA_PATH"

# --- Run Training ------------------------------------------------------------
# Check if --test flag is passed
if [[ "$1" == "--test" ]]; then
    SCRIPT="test.py"
    echo "Running: test.py"
else
    SCRIPT="train.py $MODEL_ARGS"
    echo "Running: train.py $MODEL_ARGS"
fi

apptainer exec --nv \
    --bind ${CUDA_PATH}:${CUDA_PATH} \
    --bind /home/polnirma/pose-estimation:/mnt/pose_results \
    --bind ${DATA_ROOT}/train_data:/mnt/train_data \
    --bind ${DATA_ROOT}/train_labels_all:/mnt/train_labels_all \
    --bind ${DATA_ROOT}/val_data:/mnt/val_data \
    --bind ${DATA_ROOT}/val_labels_all:/mnt/val_labels_all \
    --bind ${DATA_ROOT}/test_data:/mnt/test_data \
    --bind ${DATA_ROOT}/test_labels_all:/mnt/test_labels_all \
    --bind ${DATA_ROOT}/saved_models:/mnt/saved_models \
    ${CONTAINER_PATH} \
    bash -c "
        export PYTHONPATH=\$PYTHONPATH:/mnt/pose && \
        export QT_QPA_PLATFORM=offscreen && \
        python3 /mnt/pose/${SCRIPT}
    "
