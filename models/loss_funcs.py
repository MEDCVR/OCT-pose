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

import torch
import torch.nn as nn
import torch.nn.functional as F

class GripperPoseLoss(nn.Module):
    """
    ──────────────────────────────────────────────────────────────
    key-point layout  (indices)
      0 1   link-1 Cartesian
      2 3   link-2 Cartesian
      4 5   link-3 Cartesian          ← positional branch
      6 7 8 9 10  rotational markers ← orientation branch

    Loss =  wc * SmoothL1(kp0…5)
          + wb * SmoothL1(bone-lengths (0-1,2-3,4-5))
          + wm * SmoothL1(centre of kp0…5)
          + wr * SmoothL1(kp6…10)      ← **simple orientation term**
    ──────────────────────────────────────────────────────────────
    Network output stays 11×3 = 33, nothing else in your code
    needs to change – just swap the loss object.
    """
    def __init__(self,
                 beta : float = 0.05,
                 wc   : float = 1.0,
                 wb   : float = 0.8,
                 wm   : float = 0.1,
                 wr   : float = 0.4):
        super().__init__()
        self.wc, self.wb, self.wm, self.wr = wc, wb, wm, wr
        self.huber = nn.SmoothL1Loss(beta=beta)
        # fixed bones among positional kp
        self.bones = torch.tensor([(0,1), (2,3), (4,5)], dtype=torch.long)

    # --------------------------------------------------------------
    def forward(self, pred_flat, tgt_flat):
        """
        pred_flat, tgt_flat : [B, 33]
        """
        B = pred_flat.size(0)

        # ──── 1) positional branch ────────────────────────────────
        pos_pred = pred_flat[:, :18].view(B, 6, 3)   # kp 0-5
        pos_tgt  = tgt_flat[:,  :18].view(B, 6, 3)

        L_coord  = self.huber(pos_pred, pos_tgt)     # kp coordinates

        bp   = self.bones.to(pred_flat.device)
        len_pred = (pos_pred[:, bp[:,0]] - pos_pred[:, bp[:,1]]).norm(dim=-1)
        len_tgt  = ( pos_tgt[:, bp[:,0]] -  pos_tgt[:, bp[:,1]]).norm(dim=-1)
        L_bone   = self.huber(len_pred, len_tgt)     # bone lengths

        L_center = self.huber(pos_pred.mean(1), pos_tgt.mean(1))  # CoM

        # ──── 2) orientation branch (plain Smooth-L1) ─────────────
        rot_pred = pred_flat[:, 18:33]               # kp 6-10, still flat
        rot_tgt  = tgt_flat[:, 18:33]
        L_rot    = self.huber(rot_pred, rot_tgt)

        # ──── total ───────────────────────────────────────────────
        return ( self.wc * L_coord
               + self.wb * L_bone
               + self.wm * L_center
               + self.wr * L_rot )
    


#------------- Original v2v loss functions -------------------------------

class SoftmaxCrossEntropyWithLogits(nn.Module):
    """
    Similar to tensorflow's tf.nn.softmax_cross_entropy_with_logits
    ref: https://gist.github.com/tejaskhot/cf3d087ce4708c422e68b3b747494b9f

    The 'input' is unnormalized scores.
    The 'target' is a probability distribution.

    Shape:
        Input: (N, C), batch size N, with C classes
        Target: (N, C), batch size N, with C classes
    """

    def __init__(self):
        super(SoftmaxCrossEntropyWithLogits, self).__init__()

    def forward(self, input, target):
        loss = torch.sum(-target * F.log_softmax(input, -1), -1)
        mean_loss = torch.mean(loss)
        return mean_loss


class MixedLoss(nn.Module):
    """
    ref: https://github.com/mks0601/PoseFix_RELEASE/blob/master/main/model.py

    input: {
        'heatmap': (N, C, X, Y, Z), unnormalized
        'coord': (N, C, 3),
        'position': (N, 3),
        'orientation': (N, 3),
        'theta1': (N, 1),
        'theta2': (N, 1)
    }
    target: {
        'heatmap': (N, C, X, Y, Z), normalized
        'coord': (N, C, 3),
        'position': (N, 3),
        'orientation': (N, 3),
        'theta1': (N, 1),
        'theta2': (N, 1)
    }
    """

    def __init__(self, one_hot_heatmap: bool, heatmap_weight: float, keypoint_weight: float,
                 position_weight: float, orientation_weight: float, theta1_weight: float, theta2_weight: float):
        super(MixedLoss, self).__init__()

        if one_hot_heatmap:  # see generate_heatmap_onehot in v2v_util.py
            self.heatmap_loss = SoftmaxCrossEntropyWithLogits()
        else:
            self.heatmap_loss = nn.MSELoss()
        self.l1_loss = nn.L1Loss()
        self.mse_loss = nn.MSELoss()
        self.cosine_loss = nn.CosineSimilarity(dim=1)

        self.hm_w = heatmap_weight
        self.kp_w = keypoint_weight
        self.pos_w = position_weight
        self.ornt_w = orientation_weight
        self.t1_w = theta1_weight
        self.t2_w = theta2_weight

        # if abs(sum([self.hm_w, self.kp_w, self.pos_w, self.ornt_w, self.t1_w, self.t2_w]) - 1.0) > 1e-3:
        #     raise ValueError("The sum of the weights should be 1.0")

    def forward(self, output, target):
        heatmap_pred, keypoints_pred, position_pred, orientation_pred, theta1_pred, theta2_pred = output['heatmap'], \
            output['keypoints'], output['position'], output['orientation'], output['theta1'], output['theta2']
        heatmap_gt, keypoints_gt, position_gt, orientation_gt, theta1_gt, theta2_gt = target['heatmap'], \
            target['keypoints'], target['position'], target['orientation'], target['theta1'], target['theta2']

        keypoints_pred, keypoints_gt = keypoints_pred / heatmap_gt.shape[-3], keypoints_gt / heatmap_gt.shape[-3]
        position_pred, position_gt = position_pred / heatmap_gt.shape[-3], position_gt / heatmap_gt.shape[-3]
        theta1_pred, theta1_gt = theta1_pred / 90.0, theta1_gt / 90.0
        theta2_pred, theta2_gt = theta2_pred / 90.0, theta2_gt / 90.0

        # Heatmap Loss
        N, C = heatmap_pred.shape[0:2]
        heatmap_pred = heatmap_pred.view(N * C, -1)
        heatmap_gt = heatmap_gt.view(N * C, -1)

        hm_l = self.heatmap_loss(heatmap_pred, heatmap_gt)

        # Keypoint Loss
        kp_l = self.mse_loss(keypoints_pred, keypoints_gt)

        # Position Loss
        pos_l = self.mse_loss(position_pred, position_gt)

        # Orientation Loss
        # Cosine Similarity: 1 - same direction, -1 - opposite direction, 0 - orthogonal
        # ornt_l = (1 - self.cosine_loss(orientation_pred, orientation_gt)).mean()
        ornt_l = self.mse_loss(orientation_pred, orientation_gt)

        # Theta1 and Theta2 Losses
        t1_l = self.mse_loss(theta1_pred, theta1_gt)
        t2_l = self.mse_loss(theta2_pred, theta2_gt)

        # [WARN] The losses are NOT at equal scale
        return self.hm_w * hm_l + self.kp_w * kp_l + \
            self.pos_w * pos_l + self.ornt_w * ornt_l + self.t1_w * t1_l + self.t2_w * t2_l
