import csv

import matplotlib.pyplot as plt
import numpy as np
import torch
from keypoints.keypoint_calculations import calc_targets_np
from v2v_pose_net.src.v2v_util import extract_coord_from_output
from math import acos, degrees
#from utils.labels_util import convert_box_params_to_mm
#from lib.data_transforms import pose_from_6Dangle_reg2
from config_utils import EulerEstimation
from utils import vox_util as vox_util
import utils.util as util
from math import degrees as deg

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

class MetricsCalcRegressionMIP:
    def __init__(self, wandb_run, subset):
        self.wandb_run = wandb_run
        self.subset = subset

        self.losses = []
        self.theta1_errors = []
        self.theta2_errors = []

    def __call__(self, outputs, targets, extras, loss):
        target_theta1 = extras["theta1"].detach().cpu().numpy()
        target_theta2 = extras["theta2"].detach().cpu().numpy()

        outputs = outputs.detach().cpu().numpy()
        theta1 = outputs[:, 0] * 90.0
        theta2 = outputs[:, 1] * 90.0

        theta1_avg_error = np.mean(np.abs(theta1 - target_theta1))
        theta2_avg_error = np.mean(np.abs(theta2 - target_theta2))

        self.losses.append(loss)
        self.theta1_errors.append(theta1_avg_error)
        self.theta2_errors.append(theta2_avg_error)

        self.wandb_run.log({
            f"{self.subset}/loss": np.mean(self.losses),
            f"{self.subset}/theta1_avg_error": theta1_avg_error,
            f"{self.subset}/theta2_avg_error": theta2_avg_error,
        })

    def log_epoch(self):
        if not self.losses:
            return 0

        loss = np.mean(self.losses)

        self.wandb_run.log({
            f"{self.subset}/loss_epoch": loss,
            f"{self.subset}/theta1_avg_error_epoch": np.mean(self.theta1_errors),
            f"{self.subset}/theta2_avg_error_epoch": np.mean(self.theta2_errors),
        })

        self.losses = []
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
                target_position.detach().cpu().nummm2vox_ratiopy(), target_orientation.detach().cpu().numpy(), \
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

#####--------------------- Utility functions --------------------------------------
def angle_between_direction_vecs(vec1, vec2):
    cosine_sim = np.dot(vec1, vec2)/(np.linalg.norm(vec1)*np.linalg.norm(vec2))
    cosine_sim = np.clip(cosine_sim, -1, 1)
    return degrees(np.arccos(cosine_sim))

#####--------------------- Regression metrics --------------------------------
def calc_errs_regression(outputs, targets, size_mm):
    # Detach stuff to numpy
    b = outputs.shape[0]
    outputs = outputs.detach().cpu().numpy()
    targets = targets.detach().cpu().numpy()

    # Calculate estimated position and joint angles
    pos_err_total = 0
    theta1_err_total = 0
    theta2_err_total = 0
    for i in range(b):
        output = outputs[i, :]
        target = targets[i, :]

        # Calc average keypoint distance
        pos_gt = target[0:3]*size_mm
        pos_est = output[0:3]*size_mm
        pos_err = np.linalg.norm(pos_est - pos_gt)

        # Angles
        theta1_est = output[6] * 90
        theta1_gt = target[6] * 90
        theta2_est = output[7] * 90
        theta2_gt = output[7] * 90
        theta1_err = abs(theta1_est - theta1_gt)
        theta2_err = abs(theta2_est - theta2_gt)

        # add to running total
        pos_err_total += pos_err
        theta1_err_total += theta1_err
        theta2_err_total += theta2_err

    return pos_err_total, theta1_err_total, theta2_err_total



#####--------------------- Keypoints related metrics --------------------------------------
def euler_angle_errors_from_kps(output, target):
    '''Calculates euler angles for output and target respectively, and computes their error'''
    
    if len(target.shape) == 1:
        output = output.reshape((-1, 3))
        target = target.reshape((-1, 3))

    # Calculate euler angles for output

def get_keypoint_errors(output, target):
    # Calculate estimated position and joint angles

    if len(target.shape) == 1:
        output = output.reshape((-1, 3))
        target = target.reshape((-1, 3))
    
    # Calc average keypoint distance
    pos_err = np.linalg.norm(output - target, axis=1)
    pos_err = np.mean(pos_err)

    # Calc joint angle errors
    theta1_est = angle_between_direction_vecs(output[1, :] - output[0, :], output[3, :] - output[2, :])
    theta1_gt = angle_between_direction_vecs(target[1, :] - target[0, :], target[3, :] - target[2, :])
    theta1_err = abs(theta1_est - theta1_gt)
    theta2_est = angle_between_direction_vecs(output[3, :] - output[2, :], output[5, :] - output[4, :])
    theta2_gt = angle_between_direction_vecs(target[3, :] - target[2, :], target[5, :] - target[4, :])
    theta2_err = abs(theta2_est - theta2_gt)

    
    
    return pos_err, theta1_err, theta2_err, theta1_est, theta2_est, theta1_gt, theta2_gt

def convert_keypoints_vox2mm(keypoints_vox, metrics_dict):
    '''Converts keypoints in voxel format back to mm
    '''
    transl = metrics_dict['trans_pad'][0]
    ratio = metrics_dict["vox2mm_ratio"][0]
    kps_vox_pre_pad = keypoints_vox - np.ones((keypoints_vox.shape[0], 3)) * transl[None, :]
    return kps_vox_pre_pad * ratio[None, :]


def detach_dict_to_numpy(dict):
    """Detaches each item in dictionary to numpy"""

    for key in dict:
        item = dict[key]
        if torch.is_tensor(item):
            if item.is_cuda:
                item = item.detach().cpu().numpy()
            else:
                item = item.detach().numpy()
            if len(item.shape) == 1 and len(item) == 1:
                item = float(item)
            dict[key] = item

    return dict

def calc_errors_link_reg(outputs, metrics_dict):
    """Calculate errors for regressed link direction vectors"""
    b = outputs.shape[0]
    outputs = outputs.detach().cpu().numpy()
    metrics_dict = detach_dict_to_numpy(metrics_dict)
    vox2mm = metrics_dict["vox2mm_ratio"][0]
    theta1_err_total = 0
    theta2_err_total = 0
    for i in range(b):
        links_est_vox = outputs[i].reshape((-1, 3))
        l1_est_mm = np.multiply(links_est_vox[0, :], vox2mm)
        l2_est_mm = np.multiply(links_est_vox[1, :], vox2mm)
        l3_est_mm = np.multiply(links_est_vox[2, :], vox2mm)
        theta1_est = abs(angle_between_direction_vecs(l1_est_mm, l2_est_mm))
        if theta1_est > 180:
            theta1_est = 180 - theta1_est
        theta2_est = angle_between_direction_vecs(l2_est_mm, l3_est_mm)
        if isinstance(metrics_dict["theta1"], np.ndarray):
            theta1_err_total += abs(theta1_est - metrics_dict["theta1"][i])
            theta2_err_total += abs(theta2_est - metrics_dict["theta2"][i])
        else:
            theta1_err_total += abs(theta1_est - metrics_dict["theta1"])
            theta2_err_total += abs(theta2_est - metrics_dict["theta2"])

    return theta1_err_total/b, theta2_err_total/b

def calc_euler_extra_kps(kp1, kp2, kp1x, kp1y):
    ### Calculates rx, ry, rz from extra keypoints

    e_z = (kp2 - kp1) / np.linalg.norm(kp2 - kp1)
    e_x = (kp1x - kp1) / np.linalg.norm(kp1x - kp1)
    e_y = (kp1y - kp1) / np.linalg.norm(kp1y - kp1)

    e_x, e_y, e_z = util.gram_schmidt(e_x, e_y, e_z)

    # Ensure a deterministic coordinate frame
    if e_z[2] < 0:
        e_x, e_y, e_z = -e_x, -e_y, -e_z

    R = np.concatenate((np.expand_dims(e_x, axis=1), np.expand_dims(e_y, axis=1), np.expand_dims(e_z, axis=1)), axis=1)
    rx, ry, rz = util.rotation_matrix_to_euler(R) # Returns euler angles in degrees
    rx, ry, rz = util.normalize_euler(rx, ry, rz)

    if np.linalg.det(R)< 0:
        ry = ry-180

    return rx, ry, rz

def calc_euler_regr_rot(y_dir, z_dir):
    
    # Normalize direction vecs first
    e_y = y_dir / np.linalg.norm(y_dir)
    e_z = z_dir / np.linalg.norm(z_dir)

    e_x, e_y, e_z = util.gram_schmidt_process2(e_y, e_z)
    # Ensure a deterministic coordinate frame
    if e_z[2] < 0:
        e_x, e_y, e_z = -e_x, -e_y, -e_z

    R = np.concatenate((np.expand_dims(e_x, axis=1), np.expand_dims(e_y, axis=1), np.expand_dims(e_z, axis=1)), axis=1)
    rx, ry, rz = util.rotation_matrix_to_euler(R) # Returns euler angles in degrees
    rx, ry, rz = util.normalize_euler(rx, ry, rz)

    if np.linalg.det(R)< 0:
        ry = ry-180

    return rx, ry, rz

def calc_euler_extra_kps2(kp2, kp3, extra_kps):
    '''Calculates euler angles using new keypoint setup'''
    r_vectors = []
    r1 = (kp3 - kp2) / np.linalg.norm(kp3 - kp2)
    r_vectors.append(r1)
    r_vectors.append((extra_kps[3, :] - extra_kps[0, :]) / np.linalg.norm(extra_kps[3, :] - extra_kps[0, :]))
    r_vectors.append((extra_kps[2, :] - extra_kps[1, :]) / np.linalg.norm(extra_kps[2, :] - extra_kps[1, :]))

    r_vectors.append((kp3 - extra_kps[3, :]) / np.linalg.norm(kp3 - extra_kps[3, :]))
    r_vectors.append((kp3 - extra_kps[2, :]) / np.linalg.norm(kp3 - extra_kps[2, :]))

    ref_kp = extra_kps[4, :]
    ref_distance = np.linalg.norm(ref_kp - kp2)

    r_y = np.zeros(3)
    cntr = 0
    for i in range(len(r_vectors)):
        for j in range(i+1, len(r_vectors)):
            ry_i = np.cross(r_vectors[i], r_vectors[j])
            p = kp2 + ry_i * ref_distance * 2
            if np.linalg.norm(p - ref_kp) > np.linalg.norm(p - kp2):
                ry_i = -ry_i
            r_y += ry_i
            cntr += 1

    r_y = r_y / cntr  

    e_y = r_y / np.linalg.norm(r_y)
    e_z = r1

    e_x, e_y, e_z = util.gram_schmidt_process2(e_y, e_z)
    # Ensure a deterministic coordinate frame
    #if e_z[2] < 0:
    #    e_x, e_y, e_z = -e_x, -e_y, -e_z

    R = np.concatenate((np.expand_dims(e_x, axis=1), np.expand_dims(e_y, axis=1), np.expand_dims(e_z, axis=1)), axis=1)
    if np.linalg.det(R)< 0:
        e_x = -e_x
        e_y = -e_y
        e_z = -e_z

    R = np.concatenate((np.expand_dims(e_x, axis=1), np.expand_dims(e_y, axis=1), np.expand_dims(e_z, axis=1)), axis=1)
    if np.linalg.det(R)< 0:
        print("Not right handed")
        

    return e_x, e_y, e_z


def calc_euler_kp_inference(keypoints):
    ## Infers rx, ry, rz from "normal" keypoints
    e1 = (keypoints[3, :] - keypoints[2, :])/np.linalg.norm(keypoints[3, :] - keypoints[2, :])
    e2 = (keypoints[5, :] - keypoints[4, :])/np.linalg.norm(keypoints[5, :] - keypoints[4, :])
    angle = angle_between_direction_vecs(e1, e2)
    if round(angle, 0) == 0:
        # Math here is stolen from: https://math.stackexchange.com/questions/1521128/given-a-line-and-a-point-in-3d-how-to-find-the-closest-point-on-the-line
        # This stuff assumes that KP 4 is slightly "above" line formed by kp 3 and kp2 (which it <<should be>> with how we labelled this)
        kp2 = keypoints[2, :] # Q
        kp3 = keypoints[3, :] # R
        kp4 = keypoints[4, :] # P
        t = np.dot((kp3 - kp2), (kp2 - kp4))/np.dot((kp3 - kp2), (kp3 - kp2))
        G = kp2 - t*(kp3 - kp2)

        ey = (kp4 - G)/np.linalg.norm(kp4 - G)
        ez = e1
        ex = np.cross(ey, ez)

    else:
        ex = np.cross(e2, e1)
        ex = ex / np.linalg.norm(ex)
        ey = np.cross(ex, e1)
        ey = ey / np.linalg.norm(ey)       
        ez = e1

    e_x, e_y, e_z = util.gram_schmidt(ex, ey, ez)

    # Ensure a deterministic coordinate frame
    if e_z[2] < 0:
        e_x, e_y, e_z = -e_x, -e_y, -e_z

    R = np.concatenate((np.expand_dims(e_x, axis=1), np.expand_dims(e_y, axis=1), np.expand_dims(e_z, axis=1)), axis=1)
    rx, ry, rz = util.rotation_matrix_to_euler(R) # Returns euler angles in degrees
    rx, ry, rz = util.normalize_euler(rx, ry, rz)

    if np.linalg.det(R)< 0:
        ry = ry-180

    return rx, ry, rz

from lib.registration import kabsch_irls, kabsch
from keypoints.keypoint_model import get_keypoints, t_cb, t_ba, R_ba
def calc_errors_from_regr_mip(outputs, metrics_dict, config):
    '''Calculate errors using keypoints'''
    # Detach stuff to numpy
    b = outputs.shape[0]
    outputs = outputs.detach().cpu().numpy()
    metrics_dict = detach_dict_to_numpy(metrics_dict)
    keypoints_gt_mm = metrics_dict['keypoints_mm']
    pos_err_total = 0
    theta1_err_total = 0
    theta2_err_total = 0

    rx_err = 0
    ry_err = 0
    rz_err = 0

    rot_err = 0
    for i in range(b):
        output_pose = outputs[i]
        # Extract estimated values (assuming specific scaling/normalization)
        # Example: Position might be normalized by volume size, angles might be scaled
        pos_est_mm = output_pose[0:3] * config.size_mm
        rx_est, ry_est, rz_est = output_pose[3:6] 
        rx_est, ry_est, rz_est = rx_est * 180, ry_est * 90, rz_est * 180 
        theta1_est = output_pose[6] * 90 # Might need scaling (e.g., * 90)
        theta2_est = output_pose[7] * 90 # Might need scaling (e.g., * 90)

        # Extract ground truth values (assuming metrics_dict structure is updated)
        pos_gt_mm = metrics_dict['position_gt'][i]
        rx_gt, ry_gt, rz_gt, theta1_gt, theta2_gt = metrics_dict['angles_gt'][i]
        
        # Calculate errors
        pos_err = np.linalg.norm(pos_est_mm - pos_gt_mm)
        # Note: Euler angle errors need careful handling (wrapping, normalization)
        rx_err_i = abs(util.normalize_euler(rx_est, 0, 0)[0] - util.normalize_euler(rx_gt, 0, 0)[0]) 
        ry_err_i = abs(util.normalize_euler(0, ry_est, 0)[1] - util.normalize_euler(0, ry_gt, 0)[1]) 
        rz_err_i = abs(util.normalize_euler(0, 0, rz_est)[2] - util.normalize_euler(0, 0, rz_gt)[2]) 
        theta1_err = abs(theta1_est - theta1_gt)
        theta2_err = abs(theta2_est - theta2_gt)

        # --- Accumulate errors ---
        pos_err_total += pos_err
        theta1_err_total += theta1_err
        theta2_err_total += theta2_err

        if config.estimate_euler_angles:
            # Accumulate rotation errors
            rx_err += rx_err_i
            ry_err += ry_err_i
            rz_err += rz_err_i

    if config.estimate_euler_angles:
        return pos_err_total/b, rx_err/b, ry_err/b, rz_err/b, theta1_err_total/b, theta2_err_total/b
    else:
        return pos_err_total/b, theta1_err_total/b, theta2_err_total/b

def calc_errors_from_regr_kps(outputs, metrics_dict, config):
    '''Calculate errors using keypoints'''
    # Detach stuff to numpy
    b = outputs.shape[0]
    outputs = outputs.detach().cpu().numpy()
    metrics_dict = detach_dict_to_numpy(metrics_dict)
    keypoints_gt_mm = metrics_dict['keypoints_mm']
    pos_err_total = 0
    theta1_err_total = 0
    theta2_err_total = 0

    rx_err = 0
    ry_err = 0
    rz_err = 0

    rot_err = 0
    w = 4.53 / 2
    h = 3.84 / 2
    d = 13.86 /2
    

    for i in range(b):
        keypoints_est_vox = outputs[i].reshape((-1, 3))
        keypoints_est_mm = convert_keypoints_vox2mm(keypoints_est_vox, metrics_dict)
        pos_err, theta1_err, theta2_err, theta1_est, theta2_est, theta1_gt, theta2_gt = get_keypoint_errors(keypoints_est_mm[:6, :], keypoints_gt_mm[i, :6, :])
        pos_err = np.linalg.norm(keypoints_est_mm - keypoints_gt_mm[i], axis=1)
        pos_err = np.mean(pos_err)
        
        # add to running total
        pos_err_total += pos_err
        theta1_err_total += theta1_err
        theta2_err_total += theta2_err

        if config.estimate_euler_angles:
            keypoints_modelled = np.array([
                                    [0, 0, 0],
                                    [w, 0, 0],
                                    [-w, 0, 0],
                                    [w, 0, d],
                                    [-w, 0, d],
                                    [0, h, 0]])

            keypoints_det = np.concatenate((keypoints_est_mm[2:3, :], keypoints_est_mm[6:, :]), axis=0)
            R_est, _ = kabsch_irls(keypoints_modelled, keypoints_det, iters=30, delta=0.1)
            
            R_gt = metrics_dict['orientation'][i]

            euler_angles = util.euler_between(R_gt, R_est)
            rx_err, ry_err, rz_err = rx_err + abs(deg(euler_angles[0])), ry_err + abs(deg(euler_angles[1])), rz_err + abs(deg(euler_angles[2]))
            

    if config.estimate_euler_angles:
        return pos_err_total/b, rx_err/b, ry_err/b, rz_err/b, theta1_err_total/b, theta2_err_total/b
    else:
        return pos_err_total/b, theta1_err_total/b, theta2_err_total/b 


def calc_error_from_heatmap(output, metrics_dict, config):
    '''Calculates errors for a (voxel based) heatmap'''
    output = output.detach().cpu().numpy()
    metrics_dict = detach_dict_to_numpy(metrics_dict)
    keypoints_gt_mm = metrics_dict['keypoints_mm']
    batch_size, kps, sx, sy, sz = output.shape
    sigma = metrics_dict["sigma"] if batch_size==1 else metrics_dict["sigma"][0]
    
    pos_err_total = 0
    theta1_err_total = 0
    theta2_err_total = 0
    rx_err = 0
    ry_err = 0
    rz_err = 0

    w = 4.53 / 2
    h = 3.84 / 2
    d = 13.86 /2
    for b in range(batch_size):
        keypoints_est_vox = vox_util.heatmaps_to_keypoints(output[b, :, :, :, :], kps, sigma=sigma)
        keypoints_est_mm = convert_keypoints_vox2mm(keypoints_est_vox, metrics_dict)
        pos_err, theta1_err, theta2_err, _, _, _, _ = get_keypoint_errors(keypoints_est_mm, keypoints_gt_mm[b, :, :])
        # add to running total
        pos_err_total += pos_err
        theta1_err_total += theta1_err
        theta2_err_total += theta2_err

        if config.estimate_euler_angles:
            keypoints_modelled = np.array([
                                    [0, 0, 0],
                                    [w, 0, 0],
                                    [-w, 0, 0],
                                    [w, 0, d],
                                    [-w, 0, d],
                                    [0, h, 0]])

            keypoints_det = np.concatenate((keypoints_est_mm[2:3, :], keypoints_est_mm[6:, :]), axis=0)
            R_est, _ = kabsch_irls(keypoints_modelled, keypoints_det, iters=30, delta=0.1)
            
            R_gt = metrics_dict['orientation'][b]

            euler_angles = util.euler_between(R_gt, R_est)
            rx_err, ry_err, rz_err = rx_err + abs(deg(euler_angles[0])), ry_err + abs(deg(euler_angles[1])), rz_err + abs(deg(euler_angles[2]))

    if config.estimate_euler_angles:
        return pos_err_total/batch_size, rx_err/batch_size, ry_err/batch_size, rz_err/batch_size, theta1_err_total/batch_size, theta2_err_total/batch_size
    else:
        return pos_err_total/batch_size, theta1_err_total/batch_size, theta2_err_total/batch_size 


def calc_error_from_pcheatmap_kps(outputs, coordinates, metrics_dict):
    ''' Calculates errors of target values (joint angles, position) from estimated heatmap'''

    outputs = outputs.detach().cpu().numpy()
    coordinates = coordinates.detach().cpu().numpy()
    metrics_dict = detach_dict_to_numpy(metrics_dict)
    if isinstance(metrics_dict["num_points"], np.ndarray):
        batch_size = len(metrics_dict["num_points"])
    else:
        batch_size = 1
    
    pos_err_total = 0
    theta1_err_total = 0
    theta2_err_total = 0
    for b in range(batch_size):
        cur_coordinates = coordinates[coordinates[:, 0] == b][:, 1:]
        cur_output = outputs[coordinates[:, 0] == b]
        keypoints_est = vox_util.get_keypoints_from_pcheatmap(cur_coordinates, cur_output, num_keypoints=6, M=50, r=50)
        keypoints_est_mm = convert_keypoints_vox2mm(keypoints_est, metrics_dict)
        keypoints_gt_mm = metrics_dict["keypoints"][b]
        pos_err, theta1_err, theta2_err = get_keypoint_errors(keypoints_est_mm, keypoints_gt_mm)
        # add to running total
        pos_err_total += pos_err
        theta1_err_total += theta1_err
        theta2_err_total += theta2_err

    return pos_err_total/batch_size, theta1_err_total/batch_size, theta2_err_total/batch_size 

######## ----------------- Direct regression metrics ------------------------------------
def calc_error_from_regr_6D(output, metrics_dict):
    """Calculates the pose from the output generated by transform_regr_6D"""
    output = output.detach().cpu().numpy()
    metrics_dict = detach_dict_to_numpy(metrics_dict)

    batch_size = output.shape[0]
    pos_err = 0
    rx_err = 0
    ry_err = 0
    rz_err = 0
    theta1_err = 0
    theta2_err = 0
    for b in range(batch_size):
        pose_est = output[b, :]
        pose_gt_mm = metrics_dict["pose_gt_mm"][b, :]
        pose_est_mm = util.pose_from_6Dangle_reg2(pose_est, metrics_dict["vox2mm_ratio"][b], 
                                             metrics_dict["trans_pad"][b], metrics_dict["final_vol_shape"][b])
        pos_err += np.linalg.norm(pose_gt_mm[:3] - pose_est_mm[:3])
        rx_err += abs(pose_gt_mm[3] - pose_est_mm[3])
        ry_err += abs(pose_gt_mm[4] - pose_est_mm[4])
        rz_err += abs(pose_gt_mm[5] - pose_est_mm[5])
        theta1_err += abs(abs(pose_gt_mm[6]) - abs(pose_est_mm[6])) # Change this later after I figure out how to distinguish pos and neg angles
        theta2_err += abs(pose_gt_mm[7] - pose_est_mm[7])

    return pos_err/batch_size, rx_err/batch_size, ry_err/batch_size, rz_err/batch_size, theta1_err/batch_size, theta2_err/batch_size

#####--------------------- Bounding box related metrics (OLD!!) --------------------------------------


def metrics_box_coords(output_pos, output_dirs, target_pos, target_dirs, mm2vox_ratio):
    """Calculates the position and joint angle errors from box position and direction coordinates
    """

    # Calculate estimated position and joint angles
    pos_err = 0
    ang_err = 0
    ja_err = 0
    # Loop through volumes in batch
    batch_size = output_pos.shape[0]
    for i in range(batch_size):
        pos_err += np.linalg.norm(output_pos[i, 0, :] - target_pos[i, 0, :])
        ang_err += angle_between_direction_vecs(output_dirs[i, 0, :], target_dirs[i, 0, :])
        theta1_est = angle_between_direction_vecs(output_dirs[i, 0, :], output_dirs[i, 1, :])
        theta1_gt = angle_between_direction_vecs(target_dirs[i, 0, :], target_dirs[i, 1, :])
        theta1_err = abs(theta1_est - theta1_gt)
        theta2_est = angle_between_direction_vecs(output_dirs[i, 2, :], output_dirs[i, 1, :])
        theta2_gt = angle_between_direction_vecs(target_dirs[i, 2, :], target_dirs[i, 1, :])
        theta2_err = abs(theta2_est - theta2_gt)
        ja_err += (theta1_err + theta2_err)/2

    return pos_err/batch_size, ang_err/batch_size, ja_err/batch_size


def calc_errs_from_6dof(outputs, target, mm2vox_ratio):
    '''Assumes ouputs and target of shape (B, 6), with each row
     having having the format [x1, y1, z1, dx1, dy1, dz1, x2, y2, ...]'''
    
    # Detach stuff to numpy
    outputs = outputs.detach().cpu().numpy()
    target = target.detach().cpu().numpy()

    batch_size = outputs.shape[0]
    output = outputs.reshape((batch_size, 3, 6))
    output_pos = output[:, :, :3]
    output_dirs = output[:, :, 3:]
    target = target.reshape((batch_size, 3, 6))
    target_pos = target[:, :, :3]
    target_dirs = target[:, :, 3:]

    pos_err, ang_err, ja_err = metrics_box_coords(output_pos, output_dirs, target_pos, target_dirs, mm2vox_ratio)

    return pos_err, ang_err, ja_err

