import torch
import torch.nn as nn
import torch.nn.functional as F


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
