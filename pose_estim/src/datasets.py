import torch 
import numpy as np 
from torch.utils.data import Dataset, DataLoader, TensorDataset
import config 
import pandas as pd

def train_test_split(csv_path, split, header='infer'):
    df_data = pd.read_csv(csv_path, header=header)
    len_data = len(df_data)
    # calculate the validation data sample length
    train_split = int(len_data * split)
    # calculate the training data samples length
    valid_split = int(len_data - train_split)
    training_samples = df_data.iloc[:train_split][:]
    valid_samples = df_data.iloc[-valid_split:][:]

    return training_samples, valid_samples

class OCT_Dataset(Dataset):
    def __init__(self, samples, path):
        super().__init__()
        self.samples = samples
        self.path = path

    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, index):
        scan_path = f"{self.path}/{self.samples.iloc[index][0]}"
        vol = np.load(scan_path)

        angles = self.samples.iloc[index][1:]
        angles = np.array(angles, dtype='float32')

        return {'volume': torch.tensor(vol, dtype=torch.float32).to(config.DEVICE),
                'angles': torch.tensor(angles, dtype=torch.float32).to(config.DEVICE)
                }