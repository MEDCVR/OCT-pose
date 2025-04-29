import torch
import torch.nn as nn
import torch.nn.functional as F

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
    

class VoxelNeXtLossRot(nn.Module):
    
    def __init__(self, hm_loss_func, reg_loss_func, weights = (1, 1)):
        super().__init__()

        self.hm_loss_func = hm_loss_func
        self.reg_loss_func = reg_loss_func
        self.rot_loss_func = cosine_sim_loss2

        self.weights = weights

    def forward(self, input_hm, input_reg, target_hm, target_reg):

        target_rot = target_reg[:, 18:21]
        input_rot = input_reg[:, 18:21]
        target_reg = target_reg[:, :18]
        input_reg = input_reg[:, :18]

        hm_loss = self.hm_loss_func(input_hm, target_hm)
        reg_loss = self.reg_loss_func(input_reg, target_reg)
        rot_loss = self.rot_loss_func(input_rot, target_rot)

        total_loss = self.weights[0]*hm_loss + self.weights[1]*reg_loss + self.weights[1]*rot_loss

        return total_loss, hm_loss, reg_loss
    
import torch
import torch.nn.functional as F

def masked_l1_loss(pred, target):
    """
    Skip rows for which the target is all zeros.
    pred, target: (batch_size, 21)
    """
    # Create a mask for rows where target is non-zero
    # Here, we define "non-zero" as "the sum of absolute values > 0"
    mask = (target.abs().sum(dim=1) > 0)

    # If all are zero, mask is all False, fallback to 0
    if mask.any():
        pred_masked = pred[mask]
        target_masked = target[mask]
        loss = F.smooth_l1_loss(pred_masked, target_masked, beta=0.01)
    else:
        # if every row is zero in 'target', define some fallback
        loss = torch.tensor(0.0, device=pred.device, requires_grad=True)

    return loss


def cosine_sim_loss(pred, target, eps=1e-4):

    m = pred.shape[0]
    cosine_sim_loss = 0.0
    cntr = 0
    for i in range(m):
        pred_current = pred[i, :]
        target_current = target[i, :]

        cosine_sim_curr = torch.dot(pred_current, target_current) / ((torch.norm(pred_current) * torch.norm(target_current)) + eps)
        if not cosine_sim_curr==0:
            cosine_sim_loss += 1 - cosine_sim_curr
            cntr += 1

    return cosine_sim_loss / cntr

def cosine_sim_loss2(pred, target, eps=1e-4):
    """
    Computes the average (1 - cosine similarity) over all non-zero pairs.
    pred, target: (batch_size, D) tensors
    """

    # 1) Compute cosine similarity for each pair in the batch at once
    #    This returns shape (batch_size,).
    cos_sim = F.cosine_similarity(pred, target, dim=1, eps=eps)

    # 2) Optionally skip pairs that are effectively "invalid" 
    #    (e.g., if either pred[i] or target[i] is all-zeros, cos_sim could be NaN or 0).
    #    Here we skip if both norms are zero or if cos_sim is NaN.
    #    Adjust condition depending on what you want to skip.
    mask = ~torch.isnan(cos_sim) & (cos_sim != 0)

    if mask.any():
        loss = (1 - cos_sim[mask]).mean()
    else:
        # If everything is zero or invalid, define some fallback
        loss = torch.tensor(0.0, device=pred.device, requires_grad=True)

    return loss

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
    
class MultiViewPoseLoss(nn.Module):
    def __init__(self, beta=0.05):
        super().__init__()
        self.loss_fn = nn.SmoothL1Loss(beta=beta)

    def forward(self, pred_pose, target_pose):
        return self.loss_fn(pred_pose, target_pose)

# ──────────────────────────────────────────────────────────────
# 1. Loss helper
#    (handles both key-point regression and direct 8-vector pose)
# ──────────────────────────────────────────────────────────────
import torch.nn.functional as F
import torch

def loss_keypoints(pred, tgt,
                   beta_xyz: float = 0.05,
                   vis_mask: torch.Tensor | None = None):
    """
    pred, tgt : [B, 3K]

    Parameters
    ----------
    vis_mask : optional boolean tensor [B, K]
        If provided, only visible key-points contribute.
    """
    if vis_mask is not None:
        B, _ = pred.shape
        K    = vis_mask.shape[1]
        vis_mask = vis_mask.unsqueeze(-1).expand(-1, -1, 3)   # [B, K, 3]
        pred = pred.view(B, K, 3)  [vis_mask].view(-1, 3)
        tgt  = tgt .view(B, K, 3)  [vis_mask].view(-1, 3)
    return F.smooth_l1_loss(pred, tgt, beta=beta_xyz)


def loss_pose_vector(pred, tgt,
                     beta_pos: float = 0.05,
                     beta_rot: float = 0.05,
                     lambda_rot: float = 10.0):
    """
    pred, tgt : [B, 8]  →  (x,y,z,  qx,qy,qz,qw,  gripper)

    Returns
    -------
    scalar loss  =  pos + λ·rot + grip
    """
    pos = F.smooth_l1_loss(pred[:, :3],  tgt[:, :3],  beta=beta_pos)
    rot = F.smooth_l1_loss(pred[:, 3:7], tgt[:, 3:7], beta=beta_rot)
    gri = F.smooth_l1_loss(pred[:, 7:],  tgt[:, 7:],  beta=beta_pos)
    return pos + lambda_rot * rot + gri

# file: losses/gripper_pose_loss.py
import torch, torch.nn as nn

class GripperPoseLoss(nn.Module):
    """
    Composite loss for the gripper:
      • coordinate loss on key-points 0…5
      • fixed-bone length loss on (0,1) (2,3) (4,5)
      • optional centre-of-mass loss on key-points 0…5

    Network can still output 11·3 = 33 values – we
    simply slice out the first six when computing the loss.
    """
    def __init__(self,
                 beta: float = 0.05,
                 w_coord: float = 1.0,
                 w_bone : float = 0.8,
                 w_center: float = 0.1):
        super().__init__()
        self.beta  = beta
        self.wc, self.wb, self.wm = w_coord, w_bone, w_center
        # fixed-length pairs               (kp-index0 , kp-index1)
        self.bones = torch.tensor([(0,1), (2,3), (4,5)], dtype=torch.long)

        self.coord_loss  = nn.SmoothL1Loss(beta=beta)
        self.bone_loss   = nn.SmoothL1Loss(beta=beta)
        self.center_loss = nn.SmoothL1Loss(beta=beta)

    # ------------------------------------------------------------
    def forward(self, pred_flat, tgt_flat):
        """
        pred_flat, tgt_flat : [B, 33]  (11×3 already flattened)
        Only kp 0…5 (⇒ indices 0…17) are used for the loss.
        """
        B = pred_flat.shape[0]

        pred = pred_flat[:, :18].view(B, 6, 3)   # first  6 kp
        tgt  = tgt_flat[:,  :18].view(B, 6, 3)   # first  6 kp

        # ① coordinate term
        L_coord = self.coord_loss(pred, tgt)

        # ② bone-length term
        bp  = self.bones.to(pred.device)         # [3,2]
        pred_len = (pred[:, bp[:,0]] - pred[:, bp[:,1]]).norm(dim=-1)
        tgt_len  = ( tgt[:, bp[:,0]] -  tgt[:, bp[:,1]]).norm(dim=-1)
        L_bone = self.bone_loss(pred_len, tgt_len)

        # ③ centre (optional but useful)
        L_center = self.center_loss(pred.mean(1), tgt.mean(1))

        return self.wc * L_coord + self.wb * L_bone + self.wm * L_center
