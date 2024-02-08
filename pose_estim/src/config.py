import torch
import os

# Change this according to what PC you are using
ROOT_PATH = 'C:\\Users\\Micro Lab ML\\Desktop\\Erik\\OCT Project\\pose\\pose_estim\\'
#ROOT_PATH = 'D:\\UofT\\code libs\\pose\\'
SAVE_MODEL_PATH = os.path.join(ROOT_PATH, 'pose_estim\\saved_models\\')
OUTPUT_PATH = os.path.join(ROOT_PATH, 'pose_estim\\Output\\')

DEVICE = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')

# Define scan size for raw scans and model, in case we need to downsample
RAW_SCAN_SIZE = (60, 60, 60)
MODEL_SCAN_SIZE = (64, 128, 128) # D, H, W

# Training hyperparams
BATCH_SIZE = 2
LR = 1e-3
EPOCHS = 50

TRAIN_SPLIT = 0.9