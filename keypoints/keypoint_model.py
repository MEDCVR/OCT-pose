import numpy as np
from math import cos, sin, radians

def rpy_to_rotation_matrix(rot_x, rot_y, rot_z):
    rot_x = radians(rot_x)
    rot_y = radians(rot_y)
    rot_z = radians(rot_z)
    Rx = np.array([[1, 0, 0],
                   [0, cos(rot_x), -sin(rot_x)],
                   [0, sin(rot_x), cos(rot_x)]])
    Ry = np.array([[cos(rot_y), 0, sin(rot_y)],
                   [0, 1, 0],
                   [-sin(rot_y), 0, cos(rot_y)]])
    Rz = np.array([[cos(rot_z), -sin(rot_z), 0],
                   [sin(rot_z), cos(rot_z), 0],
                   [0, 0, 1]])
    return Rz@Ry@Rx

def t_ba(theta1, KP1_a, l1):
    alpha = (180-abs(theta1))/2
    delta_x = l1*cos(radians(alpha))
    delta_z = l1*sin(radians(alpha))

    if theta1 > 0:
        x = KP1_a[0] - delta_x
    else:
        x = KP1_a[0] + delta_x
    z = KP1_a[2] + delta_z
    y = KP1_a[1]
    return np.array([x, y, z])

def R_ba(theta1):
    theta1_rad = radians(theta1)
    return np.array([[cos(theta1_rad), 0, sin(theta1_rad)],
                     [0, 1, 0],
                     [-sin(theta1_rad), 0, cos(theta1_rad)]]).T


def t_cb(theta2, KP6_b, l2):
    R_db = np.array([[1, 0, 0],
                     [0, cos(radians(-10)), -sin(radians(-10))],
                     [0, sin(radians(-10)), cos(radians(-10))]])
    
    beta = theta2 + 10
    alpha = (180 - beta)/2
    delta_y = -l2*cos(radians(alpha))
    delta_z = l2*sin(radians(alpha))

    KP4_d = np.array([0, delta_y, delta_z])

    KP4_b = R_db@KP4_d + KP6_b

    return KP4_b

def R_cb(theta2):
    theta2 = radians(theta2)
    return np.array([[1, 0, 0],
                     [0, cos(theta2), -sin(theta2)],
                     [0, sin(theta2), cos(theta2)]])


def transform_b2a(points, Rba, tba):
    num_points = points.shape[0]

    for i in range(num_points):     
        points[i, :] = Rba@points[i, :] + tba

    return points

def transform_c2a(points, Rba, tba, Rcb, tcb):
    num_points = points.shape[0]

    for i in range(num_points):
        points[i, :] = Rba@(Rcb@points[i, :] + tcb) + tba

    return points


def get_keypoints(theta1, theta2):
    '''
    This function returns the keypoints relative to the grippers coordinate frame, 
    as defined by the CAD model. 
    '''
    # Arc lengths
    l1 = 3 #2.92370142
    l2 = 2.5 #2.43386663

    # Relative keypoint orientations (start data, this is true for every pose)
    KP0_a = np.array([0,0,0])
    KP1_a = np.array([0,0,5.06]) #
    KP2_b = np.array([0,0,0])
    KP3_b = np.array([0,0,13.86])#13.8
    KP4_c = np.array([0,0,0])
    KP5_c = np.array([0,0,7.32])  #6.82
    KPx_b = np.array([0,-0.26,4.79])

    ### Extra keypoints for euler angles
    w = 4.53 / 2
    h = 3.84 / 2
    d = 13.86 /2
    KP6_b = np.array([-w, 0, 0])
    KP7_b = np.array([w, 0, 0])
    KP8_b = np.array([-w, 0, d])
    KP9_b = np.array([w, 0, d])
    KP10_b = np.array([0, -h, 0])

    # Perform calcs and check if it matches CAD data
    tba = t_ba(theta1, KP1_a, l1)
    Rba = R_ba(theta1)

    tcb = t_cb(theta2, KPx_b, l2)
    Rcb = R_cb(theta2)

    KP2_a = Rba@KP2_b + tba
    KP3_a = Rba@KP3_b + tba

    # Transform extra keypoints for euler angles
    KP6_a = Rba@KP6_b + tba
    KP7_a = Rba@KP7_b + tba
    KP8_a = Rba@KP8_b + tba
    KP9_a = Rba@KP9_b + tba
    KP10_a = Rba@KP10_b + tba
    # Concatenate extra keypoints
    extra_kps = np.concatenate((KP6_a, KP7_a, KP8_a, KP9_a, KP10_a), axis=0)

    KP4_b = tcb
    KP5_b = Rcb@KP5_c + tcb
    KP4_a = Rba@KP4_b + tba
    KP5_a = Rba@KP5_b + tba

    keypoints_calc = np.concatenate((KP0_a, KP1_a, KP2_a, KP3_a, KP4_a, KP5_a, extra_kps), axis=0)
    keypoints_calc = np.reshape(keypoints_calc, (-1, 3))

    # Rotate by 180 deg around z-axis to adjust to CAD model origin. 
    R = rpy_to_rotation_matrix(0, 0, 180)
    for i in range(keypoints_calc.shape[0]):
        keypoints_calc[i, :] = R@keypoints_calc[i, :]

    return keypoints_calc


def get_and_transform_keypoints(theta1, theta2, x, y, z, rx, ry, rz):
    ''' This function return the keypoints relative to the global coordinate frame.
        The global origin is the top, left, rear point of the box around the STL file. 
    '''

    R_glob2grip = rpy_to_rotation_matrix(rx, ry, rz)
    t_glob2grip = np.array([x, y, z]) # Translation from global orgin to gripper, in global coordinate system 
    
    keypoints_grip = get_keypoints(theta1, theta2)

    keypoints_glob = np.zeros(keypoints_grip.shape)
    for i in range(keypoints_grip.shape[0]):
        keypoints_glob[i, :] = np.linalg.inv(R_glob2grip)@keypoints_grip[i, :] + t_glob2grip

    return keypoints_glob


def gen_local_box_coordinates(length, isHalf=False):
    ''' Generates bounding box corner point coordinates in a given links 
        local coordinate system.
    '''
    if isHalf: 
        ylow = 0
    else: 
        ylow = 2

    local_box = np.zeros((8, 3))
    local_box[0, :] = np.array([-2, -2, 0])
    local_box[1, :] = np.array([2, -2, 0])
    local_box[2, :] = np.array([2, ylow, 0])
    local_box[3, :] = np.array([-2, ylow, 0])

    local_box[4:8, :] = local_box[:4, :]
    local_box[4:8, 2] = np.ones(4)*length

    return local_box


def get_bbox_coordinates(theta1, theta2, x, y, z, rx, ry, rz):
    '''
    Calculates bounding box coordinates given the grippers position & orientation inside 
    a voxel volume and its joint angles. Coordinates are returned relative to the global 
    coordinate system (the same on used for keypoints). 
    '''

    # Arc lengths and reference points for transformations
    l1 = 3 #2.92370142
    l2 = 2.5 #2.43386663
    KP1_a = np.array([0,0,4.65])
    KP6_b = np.array([0,-0.26,4.79])

    # Get transformations between links coordinate frames
    tba = t_ba(theta1, KP1_a, l1)
    Rba = R_ba(theta1)

    tcb = t_cb(theta2, KP6_b, l2)
    Rcb = R_cb(theta2)

    # Generate bbox coordinates relative to individual links
    link0_length = 4.5
    link1_length = 14
    link2_length = 7
    box0_a = gen_local_box_coordinates(link0_length)
    box1_b = gen_local_box_coordinates(link1_length)
    box2_c = gen_local_box_coordinates(link2_length, isHalf=True)

    # Transform box coordinates so that they're all relative to the grippers
    # coordinate system
    box1_a = transform_b2a(box1_b, Rba, tba)
    box2_a = transform_c2a(box2_c, Rba, tba, Rcb, tcb)
    box_points = np.concatenate((box0_a, box1_a, box2_a), axis=0)

    # Transform box points from model csys to global voxel csys
    # Rotate by 180 deg around z-axis to adjust to CAD model origin. 
    R_flip = rpy_to_rotation_matrix(0, 0, -180)
    R_glob2grip = rpy_to_rotation_matrix(rx, ry, rz)
    t_glob2grip = np.array([x, y, z]) # Translation from global orgin to gripper, in global coordinate system 
    
    for i in range(box_points.shape[0]):
        box_points[i, :] = np.linalg.inv(R_glob2grip)@R_flip@box_points[i, :] + t_glob2grip

    return box_points