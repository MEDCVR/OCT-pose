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

    def __init__(self, eps=1e-4):
        super().__init__()
        self.eps = eps

    def forward(self, pred, target):

        pred = torch.log_softmax(pred, dim=0)
        target = torch.log_softmax(target, dim=0)

        return torch.functional.F.kl_div(pred, target, log_target=True)


class FocalMSELoss(nn.Module):
    def __init__(self, gamma=10, reduction='mean'):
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
        

def neg_loss_sparse(pred, gt, gamma=2):
    """
    Refer to https://github.com/tianweiy/CenterPoint.
    Modified focal loss. Exactly the same as CornerNet. Runs faster and costs a little bit more memory
    Args:
        pred: (batch x c x n)
        gt: (batch x c x n)
    Returns:
    """
    pos_inds = gt.eq(1).float()
    neg_inds = gt.lt(1).float()

    neg_weights = torch.pow(1 - gt, 4)

    loss = 0

    pos_loss = torch.log(pred) * torch.pow(1 - pred, gamma) * pos_inds
    neg_loss = torch.log(1 - pred) * torch.pow(pred, gamma) * neg_weights * neg_inds

    num_pos = pos_inds.float().sum()

    pos_loss = pos_loss.sum()
    neg_loss = neg_loss.sum()

    if num_pos == 0:
        loss = loss - neg_loss
    else:
        loss = loss - (pos_loss + neg_loss) / num_pos
    return loss

class FocalLossSparse(nn.Module):
    """
    Refer to https://github.com/tianweiy/CenterPoint
    """
    def __init__(self, gamma = 2):
        super(FocalLossSparse, self).__init__()
        self.neg_loss = neg_loss_sparse
        self.gamma = gamma

    def __sigmoid(self, x):
        return torch.clamp(x.sigmoid(), min=1e-4, max=1 - 1e-4)

    def forward(self, out, target):
        out = self.__sigmoid(out)
        return self.neg_loss(out, target, self.gamma)
    
