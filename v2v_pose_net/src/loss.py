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
        'coord': (N, C, 3)
    }
    target: {
        'heatmap': (N, C, X, Y, Z), normalized
        'coord': (N, C, 3)
    }
    """

    def __init__(self, one_hot_heatmap: bool, heatmap_weight=0.5):
        super(MixedLoss, self).__init__()

        if one_hot_heatmap:
            self.heatmap_loss = SoftmaxCrossEntropyWithLogits()
        else:
            self.heatmap_loss = nn.MSELoss()
        self.coord_loss = nn.L1Loss()

        self.w1 = heatmap_weight
        self.w2 = 1 - self.w1

    def forward(self, input, target):
        pred_heatmap, pred_coord = input['heatmap'], input['coord']
        gt_heatmap, gt_coord = target['heatmap'], target['coord']

        # Heatmap loss
        N, C = pred_heatmap.shape[0:2]
        pred_heatmap = pred_heatmap.view(N * C, -1)
        gt_heatmap = gt_heatmap.view(N * C, -1)

        hm_loss = self.heatmap_loss(pred_heatmap, gt_heatmap)

        # Coord L1 loss
        l1_loss = self.coord_loss(pred_coord, gt_coord)

        return self.w1 * hm_loss + self.w2 * l1_loss

# class CombinedToyDataLoss(nn.Module):
#     def __init__(self, pool_factor=2, *args, **kwargs):
#         super().__init__(*args, **kwargs)
#         self.mse = nn.MSELoss()
#         self.l1 = nn.L1Loss()
#         self.cosine = nn.CosineSimilarity()
#
#         self.pool_factor = pool_factor
#
#     # TODO: a lot of this has to be modified to support gradient flow.
#     #  For one, voxel coordinates calculation should be done using differentiable_argmax
#     def forward(self, outputs, targets):
#         keypoints = extract_coord_from_output(outputs, self.pool_factor)
#
#         target_heatmap, target_translation, target_orientation, target_angle = \
#             targets['heatmap'], targets['translation'], targets['orientation'], targets['angle']
#
#         translation = AngleDataset.calculate_parallelepipeds_translation(keypoints)
#         orientation = AngleDataset.calculate_parallelepipeds_orientation(keypoints)
#         angle = AngleDataset.calculate_parallelepipeds_angle(keypoints)
#
#         keypoint_loss = self.mse(outputs, target_heatmap)
#         translation_loss = self.l1(translation, target_translation)
#         orientation_loss = self.cosine(orientation, target_orientation)
#         angle_loss = self.mse(angle, target_angle)
#
#         return keypoint_loss + translation_loss + orientation_loss + angle_loss
