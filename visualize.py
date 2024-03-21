import os
import csv
from keypoints.keypoint_model import get_and_transform_keypoints, get_keypoints
from utils.visualize_synthetic_OCT import visualize_stl
import numpy as np

root_dir = "C:\\Users\\Micro Lab ML\\Desktop\\Erik\\OCT Project\\pose\\CAD Data\\Test Samples 3"
data = []

with open(os.path.join(root_dir, "labels.csv"), 'r', newline='') as csv_file:
    csv_reader = csv.reader(csv_file)
    for row in csv_reader:
        data.append({
            "filepath": f"{os.path.join(root_dir, row[0])}.STL",
            "x": float(row[1]),
            "y": float(row[2]),
            "z": float(row[3]),
            "theta1": float(row[4]),
            "theta2": float(row[5]),
            "rx": float(row[6]),
            "ry": float(row[7]),
            "rz": float(row[8])
        })

idx = 0
sample = data[idx]
filepath, theta1, theta2, x, y, z, rx, ry, rz = sample["filepath"], sample["theta1"], sample["theta2"], \
    sample["x"], sample["y"], sample["z"], sample["rx"], sample["ry"], sample["rz"]

# Uncomment the line beneath for data generated in future. We just need this for now because I forgot to adjust
# theta2 when exporting CAD models. So all theta2 values are +10 of what they should be.  
theta2 = theta2 - 10

keypoints = get_keypoints(theta1, theta2)

#keypoints = np.zeros((6, 3))

visualize_stl(filepath, keypoints=keypoints)