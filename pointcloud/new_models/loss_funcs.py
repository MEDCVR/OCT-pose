import torch
import torch.nn as nn

class FocalMSELoss(nn.Module):
    def __init__(self, gamma=1.0, reduction='mean'):
        """
        Focal MSE Loss function.

        Parameters:
        - gamma (float): Focusing parameter gamma >= 0. Default is 1.0.
        - reduction (str): Specifies the reduction to apply to the output:
          'none' | 'mean' | 'sum'. Default is 'mean'.
        """
        super(FocalMSELoss, self).__init__()
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, input, target):
        # Compute the squared error
        mse_loss = (input - target) ** 2

        # Compute the focal weighting factor
        # Adding a small epsilon to avoid zero division
        epsilon = 1e-6
        focal_weight = mse_loss / (mse_loss.max() + epsilon)
        focal_weight = (1 - focal_weight) ** self.gamma

        # Apply the focal weight to the MSE loss
        loss = focal_weight * mse_loss

        # Apply reduction
        if self.reduction == 'mean':
            return loss.mean()
        elif self.reduction == 'sum':
            return loss.sum()
        else:  # 'none'
            return loss
