import numpy as np


def keypoints_to_parameterized_box(keypoints : np.ndarray):
    '''
    :param keypoints: (n x 3) numpy array of keypoint coordinates, where n is number of points.
    There should be 2 keypoints per link (so 6 keypoints in our case)
    :return: (n x 3) array containing the parameterized box coordinates This contains the center point, 
    T, and box orientation, R, for each bounding box. Example for our gripper: [D0, R0, D1, R1, D2, R2]
    '''
    box_params = np.zeros(keypoints.shape)
    for i in range(keypoints.shape[0]/2):
        box_params[i*2, :] = (keypoints[i*2 + 1, :] + keypoints[i*2, :])/2
        box_params[i*2 + 1, :] = (keypoints[i*2 + 1, :] - keypoints[i*2, :])/np.linalg.norm(keypoints[i*2 + 1, :] - keypoints[i*2, :])

    return box_params