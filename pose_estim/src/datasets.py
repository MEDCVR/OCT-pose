import torch 
import numpy as np 
from torch.utils.data import Dataset, DataLoader, TensorDataset
import config 
import pandas as pd
from torch.nn.functional import interpolate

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
    def __init__(self, samples, path, resize=None):
        '''
        Dataset class containing volumetric OCT scans and their matching joint angles. 
        -------------
        :param samples: pandas dataframe containing scan names and matching joint angles. 
        Use train_test_split to import these from CSV.
        :param path: path to volumetric scans. 
        :param resize: New size that scans should have, with shape (depth, height, width). If None, the
        original shape of scans is retained. 
        '''
        super().__init__()
        self.samples = samples
        self.path = path
        self.resize = resize

    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, index):
        scan_path = f"{self.path}/{self.samples.iloc[index][0]}"
        # Remove the numbers from the scan path, since the files don't actually contain these
        scan_path = scan_path.replace(scan_path[-8:-4], "")

        vol = np.load(scan_path)
        vol = torch.tensor(vol, dtype=torch.float32).to(config.DEVICE)

        # Resize scan of shape (batch, channels, depth, height, width)
        if self.resize is not None:
            vol = interpolate(vol, self.resize, align_corners=True)

        angles = self.samples.iloc[index][1:]
        angles = np.array(angles, dtype='float32')

        return {'volume': vol,
                'angles': torch.tensor(angles, dtype=torch.float32).to(config.DEVICE)
                }