import csv

import matplotlib.pyplot as plt
import numpy as np

from keypoints.keypoint_calculations import calc_targets_np
from v2v_pose_net.src.v2v_util import extract_coord_from_output


class MetricsCalcKeypoints:
    def __init__(self, wandb_run, coordinate_adjuster, mixed_loss_enabled, subset):
        self.wandb_run = wandb_run
        self.coordinate_adjuster = coordinate_adjuster
        self.mixed_loss_enabled = mixed_loss_enabled
        self.subset = subset

        self.epoch = 0

        self.losses = []
        self.position_errors = []
        self.orientation_errors = []
        self.theta1_errors = []
        self.theta2_errors = []

        self.distances = np.linspace(0, 100, 100)
        self.accuracies = None

    def __call__(self, outputs, targets, extras, loss):
        target_position, target_orientation, target_theta1, target_theta2 = \
            extras["position"], extras["orientation"], extras["theta1"], extras["theta2"]
        target_position, target_orientation, target_theta1, target_theta2 = \
            target_position.detach().cpu().numpy(), target_orientation.detach().cpu().numpy(), \
            target_theta1.detach().cpu().numpy(), target_theta2.detach().cpu().numpy()

        if self.mixed_loss_enabled:
            # outputs = outputs["heatmap"].detach().cpu().numpy()
            # keypoints = extract_coord_from_output(outputs, self.coordinate_adjuster)
            keypoints = outputs["keypoints"].detach().cpu().numpy()
        else:
            outputs = outputs.detach().cpu().numpy()
            keypoints = extract_coord_from_output(outputs, self.coordinate_adjuster)

        position, orientation, theta1, theta2 = calc_targets_np(keypoints)

        position_avg_dist_error = np.mean(np.linalg.norm(position - target_position, axis=1))
        orientation_avg_error = np.mean(np.linalg.norm(orientation - target_orientation, axis=1))
        theta1_avg_error = np.mean(np.abs(theta1 - target_theta1))
        theta2_avg_error = np.mean(np.abs(theta2 - target_theta2))

        self.losses.append(loss)
        self.position_errors.append(position_avg_dist_error)
        self.orientation_errors.append(orientation_avg_error)
        self.theta1_errors.append(theta1_avg_error)
        self.theta2_errors.append(theta2_avg_error)

        target_keypoints = extras["keypoints"].detach().cpu().numpy()
        accuracies = compute_dist_acc(keypoints, target_keypoints, self.distances)
        if self.accuracies is None:
            self.accuracies = accuracies
        else:
            self.accuracies = np.mean(np.array([self.accuracies, accuracies]), axis=0)

        self.wandb_run.log({
            f"{self.subset}/loss": np.mean(self.losses),
            f"{self.subset}/position_avg_dist_error": position_avg_dist_error,
            f"{self.subset}/orientation_avg_error": orientation_avg_error,
            f"{self.subset}/theta1_avg_error": theta1_avg_error,
            f"{self.subset}/theta2_avg_error": theta2_avg_error,
        })

    def log_epoch(self):
        self.epoch += 1

        if not self.losses:
            return 0

        loss = np.mean(self.losses)

        self.wandb_run.log({
            f"{self.subset}/loss_epoch": loss,
            f"{self.subset}/position_avg_dist_error_epoch": np.mean(self.position_errors),
            f"{self.subset}/orientation_avg_error_epoch": np.mean(self.orientation_errors),
            f"{self.subset}/theta1_avg_error_epoch": np.mean(self.theta1_errors),
            f"{self.subset}/theta2_avg_error_epoch": np.mean(self.theta2_errors),
        })

        self.losses = []
        self.position_errors = []
        self.orientation_errors = []
        self.theta1_errors = []
        self.theta2_errors = []

        if self.epoch % 50 == 0:
            _, ax = plt.subplots()
            for i in range(len(self.accuracies)):
                ax.plot(self.distances, self.accuracies[i], label=f"{i}")
            ax.legend()
            ax.set_xlabel('Maximum allowed distance to GT (mm)')
            ax.set_ylabel('Fraction of samples within distance')
            self.wandb_run.log({f"{self.subset} Distance Accuracies Epoch {self.epoch}": ax})

            self.accuracies = None

        return loss


class MetricsCalcRegression:
    def __init__(self, wandb_run, subset):
        self.wandb_run = wandb_run
        self.subset = subset

        self.losses = []
        self.position_errors = []
        self.orientation_errors = []
        self.theta1_errors = []
        self.theta2_errors = []

    def __call__(self, outputs, targets, extras, loss):
        target_position = extras["position"].detach().cpu().numpy()
        target_orientation = extras["orientation"].detach().cpu().numpy()
        target_theta1 = extras["theta1"].detach().cpu().numpy()
        target_theta2 = extras["theta2"].detach().cpu().numpy()

        outputs = outputs.detach().cpu().numpy()
        position = outputs[:, :3] * np.array([dim[0].detach().cpu().numpy() for dim in extras["volume_size"]])
        orientation = outputs[:, 3:6]
        theta1 = outputs[:, 6] * 90.0
        theta2 = outputs[:, 7] * 90.0

        position_avg_dist_error = np.mean(np.linalg.norm(position - target_position, axis=1))
        orientation_avg_error = np.mean(np.linalg.norm(orientation - target_orientation, axis=1))
        theta1_avg_error = np.mean(np.abs(theta1 - target_theta1))
        theta2_avg_error = np.mean(np.abs(theta2 - target_theta2))

        self.losses.append(loss)
        self.position_errors.append(position_avg_dist_error)
        self.orientation_errors.append(orientation_avg_error)
        self.theta1_errors.append(theta1_avg_error)
        self.theta2_errors.append(theta2_avg_error)

        self.wandb_run.log({
            f"{self.subset}/loss": np.mean(self.losses),
            f"{self.subset}/position_avg_dist_error": position_avg_dist_error,
            f"{self.subset}/orientation_avg_error": orientation_avg_error,
            f"{self.subset}/theta1_avg_error": theta1_avg_error,
            f"{self.subset}/theta2_avg_error": theta2_avg_error,
        })

    def log_epoch(self):
        if not self.losses:
            return 0

        loss = np.mean(self.losses)

        self.wandb_run.log({
            f"{self.subset}/loss_epoch": loss,
            f"{self.subset}/position_avg_dist_error_epoch": np.mean(self.position_errors),
            f"{self.subset}/orientation_avg_error_epoch": np.mean(self.orientation_errors),
            f"{self.subset}/theta1_avg_error_epoch": np.mean(self.theta1_errors),
            f"{self.subset}/theta2_avg_error_epoch": np.mean(self.theta2_errors),
        })

        self.losses = []
        self.position_errors = []
        self.orientation_errors = []
        self.theta1_errors = []
        self.theta2_errors = []

        return loss


def compute_dist_acc(pred, gt, dist):
    """
    Computes Percentage of Correct Keypoints within a Tolerance (PCK) metric

    pred: (N, K, 3)
    gt: (N, K, 3)
    dist: (M, )

    return acc: (K, M)
    """
    assert pred.shape == gt.shape
    assert len(pred.shape) == 3

    N, K = pred.shape[0], pred.shape[1]
    err_dist = np.sqrt(np.sum((pred - gt) ** 2, axis=2))  # (N, K)

    acc = np.zeros((K, dist.shape[0]))

    for i, d in enumerate(dist):
        acc_d = (err_dist < d).sum(axis=0) / N
        acc[:, i] = acc_d

    return acc


class ResultsCollector:
    def __init__(self, keypoints, mixed_loss_enabled=False, coordinate_adjuster=None):
        self.keypoints = keypoints
        self.mixed_loss_enabled = mixed_loss_enabled
        self.coordinate_adjuster = coordinate_adjuster

        self.position_errors = []
        self.orientation_errors = []
        self.theta1_errors = []
        self.theta2_errors = []

    def __call__(self, outputs, targets, extras):
        # TODO: this was practically copied from metrics.py, refactor this
        if self.keypoints:
            target_position, target_orientation, target_theta1, target_theta2 = \
                extras["position"], extras["orientation"], extras["theta1"], extras["theta2"]
            target_position, target_orientation, target_theta1, target_theta2 = \
                target_position.detach().cpu().numpy(), target_orientation.detach().cpu().numpy(), \
                    target_theta1.detach().cpu().numpy(), target_theta2.detach().cpu().numpy()

            if self.mixed_loss_enabled:
                # outputs = outputs["heatmap"].detach().cpu().numpy()
                # keypoints = extract_coord_from_output(outputs, self.coordinate_adjuster)
                keypoints = outputs["keypoints"].detach().cpu().numpy()
            else:
                outputs = outputs.detach().cpu().numpy()
                keypoints = extract_coord_from_output(outputs, self.coordinate_adjuster)

            position, orientation, theta1, theta2 = calc_targets_np(keypoints)
        else:
            target_position = extras["position"].detach().cpu().numpy()
            target_orientation = extras["orientation"].detach().cpu().numpy()
            target_theta1 = extras["theta1"].detach().cpu().numpy()
            target_theta2 = extras["theta2"].detach().cpu().numpy()

            outputs = outputs.detach().cpu().numpy()
            position = outputs[:, :3] * np.array([dim[0].detach().cpu().numpy() for dim in extras["volume_size"]])
            orientation = outputs[:, 3:6]
            theta1 = outputs[:, 6] * 90.0
            theta2 = outputs[:, 7] * 90.0

        # Compute errors and store them
        position_avg_dist_error = np.linalg.norm(position - target_position, axis=1)
        orientation_avg_error = np.linalg.norm(orientation - target_orientation, axis=1)
        theta1_avg_error = np.abs(theta1 - target_theta1)
        theta2_avg_error = np.abs(theta2 - target_theta2)

        self.position_errors.extend(position_avg_dist_error.astype(np.float32))
        self.orientation_errors.extend(orientation_avg_error.astype(np.float32))
        self.theta1_errors.extend(theta1_avg_error.astype(np.float32))
        self.theta2_errors.extend(theta2_avg_error.astype(np.float32))


def write_results_csv(collector, filepath):
    with open(filepath, mode='w') as file:
        writer = csv.writer(file)
        writer.writerow(['position_error', 'orientation_error', 'theta1_error', 'theta2_error'])
        for i in range(len(collector.position_errors)):
            writer.writerow([collector.position_errors[i], collector.orientation_errors[i],
                             collector.theta1_errors[i], collector.theta2_errors[i]])
