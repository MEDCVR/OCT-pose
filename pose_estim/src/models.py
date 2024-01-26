import torch
import torch.nn as nn
import torch.nn.functional as F


class Zunair(nn.Module):
    """
    This model was originally developed for binary classification of CT scans, 
    but has been modified here to regress joint angles directly. This serves as an
    initial starting point to "get going" with 3D CNNs
 

    Link to paper: https://arxiv.org/abs/2007.13224 
    """

    def __init__(self):
        super().__init__()
        self.block1 = self.__feature_extraction(1, 64)
        self.block2 = self.__feature_extraction(64, 64)
        self.block3 = self.__feature_extraction(64, 128)
        self.block4 = self.__feature_extraction(128, 256)
        
        # Dimension after flattening layer, figure this out
        in_dim = 5
        self.linear_block = nn.Sequential(
            nn.Linear(in_dim, 512),
            nn.ReLU(),
            nn.Dropout1d(0.3),
            # No activation function after this because we do regression
            nn.Linear(512, 2)
        )
        

    def forward(self, x):
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.block4(x)

        # Linear Block
        N, C, D, W, H = x.shape()
        linear = self.__linear_block(C*D*W*H)

        return linear(x)    
    
    def __linear_block(self, in_channels):
        return nn.Sequential(
                nn.Flatten(),
                nn.Linear(in_channels, 512),
                nn.ReLU(),
                nn.Dropout1d(0.3),
                # No activation function after this because we do regression
                nn.Linear(512, 2)
            )
            
    def __feature_extraction(self, in_channels, out_channels):
        return nn.Sequential(
            nn.Conv3d(in_channels, out_channels, kernel_size=3),
            nn.ReLU(),
            nn.MaxPool3d(kernel_size=2),
            nn.BatchNorm3d(out_channels)
        )