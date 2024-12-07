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
        


class WeightedMSELoss(nn.Module):
    def __init__(self, weight=None, reduction='mean'):
        """
        Weighted MSE Loss function.

        Parameters:
        - weight (torch.Tensor): A manual rescaling weight given to each class (positive and negative voxels).
          Tensor of size 2: [weight_for_negative_class, weight_for_positive_class].
        - reduction (str): Specifies the reduction to apply to the output:
          'none' | 'mean' | 'sum'. Default is 'mean'.
        """
        super(WeightedMSELoss, self).__init__()
        self.weight = weight
        self.reduction = reduction

    def forward(self, input, target):
        # Compute the squared error
        loss = (input - target) ** 2

        if self.weight is not None:
            # Create a weight tensor based on the target values
            weight_map = torch.zeros_like(target)
            weight_map[target == 0] = self.weight[0]  # Weight for negative class
            weight_map[target > 0] = self.weight[1]   # Weight for positive class

            # Apply the weights
            loss = loss * weight_map

        # Apply reduction
        if self.reduction == 'mean':
            return loss.mean()
        elif self.reduction == 'sum':
            return loss.sum()
        else:  # 'none'
            return loss


class LinkAngleLoss(nn.Module):
    def __init__(self, num_links):
        super().__init__()
        self.num_links = num_links

    def forward(self, output, target):
        
        if len(output.shape) > 1:
            batch_size = output.shape[0]
            num_samples = self.num_links * batch_size
            loss = 0
            for b in range(batch_size):
                curr_out = output[b]
                curr_tar = target[b]
                for i in range(self.num_links):
                    l_out = curr_out[i*3:i*3+3]
                    l_tar = curr_tar[i*3:i*3+3]
                    loss += torch.acos(torch.dot(l_out, l_tar)/(torch.norm(l_out)*torch.norm(l_tar)))
        else:
            num_samples = self.num_links
            for i in range(self.num_links):
                    l_out = curr_out[i*3:i*3+3]
                    l_tar = curr_tar[i*3:i*3+3]
                    loss += torch.acos(torch.dot(l_out, l_tar)/(torch.norm(l_out)*torch.norm(l_tar)))

        return loss / num_samples
