import os
import json

import numpy as np

from keypoints.keypoint_calculations import calc_targets_np


def calc_avg(targets):
    position = np.mean([target[0] for target in targets], axis=0)
    orientation = np.mean([target[1] for target in targets], axis=0)
    theta1 = np.mean([target[2] for target in targets])
    theta2 = np.mean([target[3] for target in targets])

    return position, orientation, theta1, theta2


if __name__ == "__main__":
    data_path = "C:/Data/OCT/ISMR OCT Data - Downsampled Labels/"
    people = ["Anton", "Erik"]
    annotation_type = "keypoints"
    directories = ["Bot1", "Bot2", "Side1", "Side2", "Top1", "Top2"]

    num_files = 0
    position_avg_error = 0
    orientation_avg_error = 0
    theta1_avg_error = 0
    theta2_avg_error = 0

    for directory in directories:
        files = os.listdir(os.path.join(data_path, people[0], annotation_type, directory))
        num_files += len(files) * len(people)
        for filename in files:
            annotations = []
            for person in people:
                with open(os.path.join(data_path, person, annotation_type, directory, filename), "r") as f:
                    annotations.append(json.load(f))

            targets = []
            for annotation in annotations:
                targets.append(calc_targets_np(np.array(annotation["keypoints"])))

            position_error = []
            orientation_error = []
            theta1_error = []
            theta2_error = []

            targets_avg = calc_avg(targets)
            for i in range(len(targets)):
                position_error.append(np.linalg.norm(targets[i][0] - targets_avg[0], axis=0))
                orientation_error.append(np.linalg.norm(targets[i][1] - targets_avg[1], axis=0))
                theta1_error.append(np.abs(targets[i][2] - targets_avg[2]))
                theta2_error.append(np.abs(targets[i][3] - targets_avg[3]))

            position_avg_error += np.mean(position_error)
            orientation_avg_error += np.mean(orientation_error)
            theta1_avg_error += np.mean(theta1_error)
            theta2_avg_error += np.mean(theta2_error)

    position_avg_error /= num_files
    orientation_avg_error /= num_files
    theta1_avg_error /= num_files
    theta2_avg_error /= num_files

    print(f"Position average error: {position_avg_error}")
    print(f"Orientation average error: {orientation_avg_error}")
    print(f"Theta1 average error: {theta1_avg_error}")
    print(f"Theta2 average error: {theta2_avg_error}")

# Keypoints
# Position average error: 1.5789205067377052
# Orientation average error: 0.007544013488876021
# Theta1 average error: 0.7247749085298949
# Theta2 average error: 0.2860624263389511

# Bounding boxes
# Position average error: 5.077674999301699
# Orientation average error: 0.00833267352243591
# Theta1 average error: 2.1733714806922055
# Theta2 average error: 0.184965852557236
