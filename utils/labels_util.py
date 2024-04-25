import numpy as np


def keypoints_to_parameterized_box(keypoints : np.ndarray):
    '''
    :param keypoints: (n x 3) numpy array of keypoint coordinates, where n is number of points.
    There should be 2 keypoints per link (so 6 keypoints in our case)
    :return: (n x 3) array containing the parameterized box coordinates This contains the center point, 
    D, and box orientation, R, for each bounding box. Example for our gripper: [D0, R0, D1, R1, D2, R2]
    '''
    box_params = np.zeros(keypoints.shape)
    assert(keypoints.shape[0] % 2 == 0, "We need two keypoints per link to process bounding box parameters for each link.")
    num_links = int(keypoints.shape[0]/2)
    for i in range(num_links):
        box_params[i*2, :] = (keypoints[i*2 + 1, :] + keypoints[i*2, :])/2
        box_params[i*2 + 1, :] = (keypoints[i*2 + 1, :] - keypoints[i*2, :])/np.linalg.norm(keypoints[i*2 + 1, :] - keypoints[i*2, :])

    return box_params


def convert_box_params_to_mm(box_params: np.ndarray, ratio: np.ndarray):
    """
    Converts a vector containing the bounding box parameterizations 
    [D0, R0, D1, R1, D2, R2, ..., Dn, Rn] from voxels to mm, where D is the distance
    in voxels and R is an orientation vector in voxels. 
    
    Parameters:
    --------------
    box_params : 1d array - parameterized box coordinates in the form [D0, R0, D1, R1, D2, R2, ..., Dn, Rn], 
    where D is the location of the center of each box (in voxels) and R is an orientation vector of that box.
    ratio : 1d array - ratio of mm/voxels for each volume dimension

    Return: parameterized box coordinates in mm. 
    """

    box_params = np.reshape(box_params, (-1, 3))
    box_params_mm = np.zeros(box_params.shape) 
    box_params_mm = box_params * ratio # mm = (mm/vox)*vox

    return box_params_mm.flatten()