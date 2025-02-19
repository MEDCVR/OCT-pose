import torch
import torch.nn as nn

class VoxelNeXtLoss(nn.Module):
    
    def __init__(self, hm_loss_func, reg_loss_func, weights = (1, 1)):
        super().__init__()

        self.hm_loss_func = hm_loss_func
        self.reg_loss_func = reg_loss_func

        self.weights = weights

    def forward(self, input_hm, input_reg, target_hm, target_reg):

        hm_loss = self.hm_loss_func(input_hm, target_hm)
        reg_loss = self.reg_loss_func(input_reg, target_reg)

        total_loss = self.weights[0]*hm_loss + self.weights[1]*reg_loss

        return total_loss, hm_loss, reg_loss


class KLDivLoss(nn.Module):

    def __init__(self, eps=1e-4, keypoint_center=False):
        super().__init__()
        self.keypoint_center = keypoint_center
        self.eps = eps

    def forward(self, pred, target):

        if self.keypoint_center:

            pred = torch.clamp(pred.sigmoid(), min=self.eps, max=1-self.eps)
            pred = pred / pred.sum()
            pred = torch.log(pred)
            target = torch.clamp(target, min=self.eps, max=1-self.eps)
            target = target / target.sum()
            target = torch.log(target)
        else:
            pred = torch.log_softmax(pred, dim=0)
            target = torch.log_softmax(target, dim=0)

        return torch.functional.F.kl_div(pred, target, log_target=True)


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