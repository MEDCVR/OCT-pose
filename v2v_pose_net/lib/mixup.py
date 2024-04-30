import numpy as np
import torch


# Mixup: Beyond Empirical Risk Minimization https://arxiv.org/abs/1710.09412
class Mixup:
    def __init__(self, alpha=0.2):
        self.alpha = alpha

    def __call__(self, inputs, targets, _):
        if self.alpha > 0:
            lam = np.random.beta(self.alpha, self.alpha)
        else:
            lam = 1
        # lam = 0.5

        batch_size = len(inputs)
        idx = torch.randperm(batch_size)
        # idx = list(range(batch_size))[::-1]

        mixed_inputs, mixed_targets, mixed_extras = [], [], []
        for i in range(batch_size):
            data1, target1 = inputs[i], targets[i]
            data2, target2 = inputs[idx[i]], targets[idx[i]]

            mixed_data = lam * data1 + (1 - lam) * data2
            mixed_target = lam * target1 + (1 - lam) * target2

            mixed_inputs.append(mixed_data)
            mixed_targets.append(mixed_target)
            mixed_extras.append(None)

        return mixed_inputs, mixed_targets, mixed_extras


if __name__ == "__main__":
    import sys
    sys.path.insert(1, '../')  # due to transform_keypoints import

    from datasets.real_dataset import RealDataset
    from utils.vis_util import visualize_volume
    from v2v_pose_net.train import transform_keypoints
    from v2v_pose_net.config import BaseConfig
    from functools import partial
    from dataclasses import dataclass


    @dataclass(frozen=True)
    class Config(BaseConfig):
        downsample_factor: int = 1
        slices28: bool = False


    dataset = RealDataset(data_root='C:/Data/OCT/ISMR OCT Data - Downsampled', labels_dir='keypoints_anton',
                          transform=partial(transform_keypoints, config=Config(), augmentations=[]))
    mixup = Mixup(alpha=0.6)

    v1, h1, e1 = dataset[np.random.randint(0, len(dataset))]
    v2, h2, e2 = dataset[np.random.randint(0, len(dataset))]

    v_mix, h_mix, _ = mixup([v1, v2], [h1, h2], [e1, e2])[0]
    v_mix, h_mix = v_mix[0].numpy(), h_mix.numpy()

    v_mix[:, -10:, :] = 0
    visualize_volume(v_mix, heatmaps=h_mix)
