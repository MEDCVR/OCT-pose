import torch

# Change this according to what PC you are using
ROOT_PATH = 'D:\\UofT\\code libs\\pose\\'

DEVICE = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')

# Define scan size for raw scans and model, in case we need to downsample
RAW_SCAN_SIZE = (60, 60, 60)
MODEL_SCAN_SIZE = (60, 60, 60)

# Training hyperparams
BATCH_SIZE = 4
LR = 1e-3
EPOCHS = 50
