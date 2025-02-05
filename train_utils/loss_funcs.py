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
            weight_map[target < 0.8] = self.weight[0]  # Weight for negative class
            weight_map[target > 0.8] = self.weight[1]   # Weight for positive class
            weight_map[target == 0.8] = self.weight[1]  
            # Apply the weights
            loss = loss * weight_map

        # Apply reduction
        if self.reduction == 'mean':
            return loss.mean()
        elif self.reduction == 'sum':
            return loss.sum()
        else:  # 'none'
            return loss

class LinkOrienLoss(nn.Module):
    def __init__(self, num_links, eps=1e-6):
        super().__init__()
        self.num_links = num_links
        self.eps = eps

    def forward(self, outputs, targets):
        batch_size = outputs.shape[0]
        loss = 0
        for b in range(batch_size):
            output = outputs[b]
            target = targets[b]
            curr_loss = 0
            for i in range(self.num_links):
                l_out = output[i*3:i*3+3]
                l_tar = target[i*3:i*3+3]
                norm_out = torch.norm(l_out) + self.eps
                norm_tar = torch.norm(l_tar) + self.eps
                cosine_sim = torch.dot(l_out, l_tar)/(norm_out * norm_tar)
                x_clamped = torch.clamp(cosine_sim, -1+self.eps, 1-self.eps)
                curr_loss += torch.acos(cosine_sim)
            loss += curr_loss/self.num_links
        
        return loss/batch_size

def pcheatmap_loss(outputs, targets):

    _, hmap_size = targets.shape
    num_keypoints = int(hmap_size/4)
    loss = 0
    batch_size = len(torch.unique())
    for b in range(batch_size):
        output = outputs[b]
        target = targets[b]
        item_loss = 0
        for j in range(num_keypoints):
            Hj_hat = output[:, j]
            Hj = target[:, j]
            Uj_hat = output[:, num_keypoints+3*j:num_keypoints+3*j+3]
            Uj = target[:, num_keypoints+3*j:num_keypoints+3*j+3]

            item_loss += torch.sum(torch.square(Hj_hat - Hj)) + torch.sum(torch.square(torch.norm(Uj_hat - Uj, dim=1)))
        loss += item_loss/num_keypoints

    return loss/batch_size 


class PointNetHeatmapLoss(nn.Module):
    def __init__(self, num_keypoints=4):
        """
        Initializes the loss function for the two-stacked hierarchical PointNet.
        
        Args:
            num_modules: Number of stacked network modules (T in the equation, default T=2).
            num_keypoints: Number of keypoints (J in the equation).
        """
        super(PointNetHeatmapLoss, self).__init__()
        self.num_keypoints = num_keypoints

    def forward(self, output, target):
        """
        Computes the loss for the given output and target.

        Args:
            output: A list of size T, where each element is a [N x 4J] tensor containing
                    the predicted H and U for all keypoints in the current module.
            target: A list of size T, where each element is a [N x 4J] tensor containing
                    the ground truth H and U for all keypoints.

        Returns:
            loss: The computed loss value.
        """
        
        # Extract H (heatmap values) and U (vector fields) for all keypoints
        pred_H = output[:, :self.num_keypoints]  # Shape: [N, J]
        pred_U = output[:, self.num_keypoints:].view(-1, self.num_keypoints, 3)  # Shape: [N, J, 3]
        
        gt_H = target[:, :self.num_keypoints]  # Shape: [N, J]
        gt_U = target[:, self.num_keypoints:].view(-1, self.num_keypoints, 3)  # Shape: [N, J, 3]

        # Compute the squared difference for H (heatmap values)
        H_loss = (pred_H - gt_H).pow(2).mean()

        # Compute the squared difference for U (vector field values)
        U_loss = (pred_U - gt_U).pow(2).mean()

        # Add the intermediate loss
        loss = H_loss + U_loss

        return loss


class VoxelNeXtLoss(nn.Module):
    
    def __init__(self, gamma = 10, l1_beta = 0.05, weights = (1, 1), reduction='mean'):
        super().__init__()

        self.focal_loss = torch.nn.MSELoss() #FocalMSELoss(gamma = gamma)
        self.smooth_l1 = nn.SmoothL1Loss(reduction = reduction, beta=l1_beta)
        #self.mse = torch.nn.MSELoss(reduction=reduction)
        self.weights = weights

    def forward(self, input_hm, input_reg, target_hm, target_reg):

        hm_loss = self.focal_loss(input_hm, target_hm)
        reg_loss = self.smooth_l1(input_reg, target_reg)

        total_loss = self.weights[0]*hm_loss + self.weights[1]*reg_loss

        return total_loss, hm_loss, reg_loss


class GradNormLoss(nn.Module):
    def __init__(self, num_losses, alpha=1.5):
        """
        Args:
            num_losses: Number of individual loss components (e.g., heatmap, regression).
            alpha: Hyperparameter controlling the strength of GradNorm adjustment.
        """
        super(GradNormLoss, self).__init__()
        self.alpha = alpha
        self.num_losses = num_losses

        # Initialize task weights (one for each loss component)
        self.task_weights = nn.Parameter(torch.ones(num_losses, requires_grad=True)).cuda()
        
        # Target task loss ratios
        self.initial_losses = None  # To be computed after the first forward pass

    def forward(self, losses, step):
        """
        Args:
            losses: List of individual losses [loss1, loss2, ..., lossN].
            step: Current training step (used for initializing target loss ratios).
        Returns:
            Weighted total loss and GradNorm loss adjustment.
        """
        # Convert list of losses to a tensor
        losses = torch.stack(losses)  # Convert list to tensor of shape [num_losses]

        if step == 0:  # Initialize target loss ratios
            self.initial_losses = losses.detach().clone()

        # Compute target gradient norm ratios based on initial losses
        target_ratios = losses / self.initial_losses
        target_ratios = target_ratios / target_ratios.mean()

        # Compute total weighted loss
        weighted_losses = self.task_weights * losses
        total_loss = weighted_losses.sum()

        # Compute current gradient norms for each loss component
        grads = torch.autograd.grad(total_loss, self.task_weights, retain_graph=True)[0]
        grad_norms = grads * self.task_weights.detach()

        # Compute GradNorm adjustment loss
        grad_diff = grad_norms - target_ratios * grad_norms.mean()
        gradnorm_loss = (grad_diff.abs() ** self.alpha).mean()

        # Update task weights dynamically (using gradient descent)
        with torch.no_grad():  # Ensure this doesn't break the computation graph
            self.task_weights.data -= 0.1 * grad_diff.data  # Learning rate for GradNorm adjustment

        # Return the total weighted loss
        return total_loss + gradnorm_loss
    

def neg_loss_sparse(pred, gt):
    """
    Refer to https://github.com/tianweiy/CenterPoint.
    Modified focal loss. Exactly the same as CornerNet. Runs faster and costs a little bit more memory.
    """
    pos_inds = gt.eq(1).float()
    neg_inds = gt.lt(1).float()

    # Avoid numerical instability in weights and predictions
    pred = torch.clamp(pred, min=1e-4, max=1 - 1e-4)
    neg_weights = torch.pow(1 - gt, 4)  # Reduced power for stability

    pos_loss = torch.log(pred) * torch.pow(1 - pred, 2) * pos_inds
    neg_loss = torch.log(1 - pred) * torch.pow(pred, 2) * neg_weights  * neg_inds #

    num_pos = pos_inds.float().sum()

    pos_loss = pos_loss.sum()
    neg_loss = neg_loss.sum()

    # Handle cases with no positive samples
    if num_pos == 0:
        loss = -neg_loss
    else:
        loss = -(pos_loss + neg_loss) / (num_pos + 1e-4)  # Add epsilon to avoid division by zero

    return loss


class FocalLossSparse(nn.Module):
    """
    Refer to https://github.com/tianweiy/CenterPoint
    """
    def __init__(self, gamma=4):
        super(FocalLossSparse, self).__init__()
        self.neg_loss = neg_loss_sparse
        self.gamma = gamma

    def __sigmoid(self, x):
        y = torch.clamp(x.sigmoid(), min=1e-4, max=1 - 1e-4)  # Clamp sigmoid output
        return y    

    def forward(self, out, target):
        out = self.__sigmoid(out)
        return self.neg_loss(out, target)



class MixedHeatmapLoss(nn.Module):

    def __init__(self):
        super().__init__()

        self.hm_loss = FocalMSELoss(gamma=10)
        self.mse_loss = nn.MSELoss()

    def forward(self, out, target, indices):
        hm_loss = self.hm_loss(out, target)

        dist_loss = 0.0
        distance = 0.0
        num_keypoints = target.shape[1] 
        for i in range(num_keypoints):
            cl_vox_idx_gt = torch.topk(target[:, i], k=1).indices.squeeze()
            cl_vox_idx_pred = torch.topk(out[:, i], k=1).indices.squeeze()
            cl_vox_gt = indices[cl_vox_idx_gt, :]
            cl_vox_pred = indices[cl_vox_idx_pred, :]
            dist_loss += self.mse_loss(cl_vox_pred, cl_vox_gt)
            distance += torch.norm(cl_vox_pred.detach() - cl_vox_gt.detach())
        dist_loss = dist_loss/num_keypoints
        distance = distance/num_keypoints

        return hm_loss + distance
        

class WeightedL1Loss(nn.Module):

    def __init__(self):
        super().__init__()

    def forward(self, out, target):
        loss = torch.mul(target, abs(target - out))

        return loss.mean()
import torch.nn.functional as F
def kl_div_loss(pred, target):
    pred = torch.clamp(pred, 1e-8, 1.0)
    target = torch.clamp(target, 1e-8, 1.0)
    return F.kl_div(pred.log(), target, reduction='batchmean')


