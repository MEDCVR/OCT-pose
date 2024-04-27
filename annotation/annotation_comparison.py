import os
import json

import numpy as np

from keypoints.keypoint_calculations import calc_targets_np


def calc_mean(targets):
    position = np.mean([target[0] for target in targets], axis=0)
    orientation = np.mean([target[1] for target in targets], axis=0)
    theta1 = np.mean([target[2] for target in targets])
    theta2 = np.mean([target[3] for target in targets])

    return position, orientation, theta1, theta2


if __name__ == "__main__":
    data_path = "C:/Data/OCT/ISMR OCT Data - Downsampled Labels/"
    people = [
        "Anton",
        "Erik",
        "Nirmal"
    ]
    annotation_type = "bounding boxes"
    directories = ["Bot1", "Bot2", "Side1", "Side2", "Top1", "Top2"]

    num_files = 0

    keypoints_avg_error = np.array([0] * 6, dtype=np.float32)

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
                    data = json.load(f)
                    keypoints = np.array(data["keypoints"])
                    annotations.append(keypoints)

            keypoints_error = np.array([0] * 6, dtype=np.float32)
            annotations_avg = np.mean(annotations, axis=0)
            for i in range(len(annotations)):
                for j in range(len(annotations[i])):
                    keypoints_error[j] += np.linalg.norm(annotations[i][j] - annotations_avg[j], axis=0)
            keypoints_avg_error += keypoints_error / len(annotations)

            targets = []
            for annotation in annotations:
                targets.append(list(calc_targets_np(annotation)))

            # for i in range(len(targets)):
            #     targets[i][2] = np.abs(targets[i][2])
            #     targets[i][3] = np.abs(targets[i][3])

            position_error = 0.0
            orientation_error = 0.0
            theta1_error = 0.0
            theta2_error = 0.0

            targets_mean = calc_mean(targets)
            for i in range(len(targets)):
                position_error += np.linalg.norm(targets[i][0] - targets_mean[0], axis=0)
                orientation_error += np.linalg.norm(targets[i][1] - targets_mean[1], axis=0)
                theta1_error += np.abs(targets[i][2] - targets_mean[2])
                theta2_error += np.abs(targets[i][3] - targets_mean[3])

            # if theta1_error / len(targets) > 2.0:
            #     print(filename, directory, theta1_error / len(targets))

            position_avg_error += position_error / len(targets)
            orientation_avg_error += orientation_error / len(targets)
            theta1_avg_error += theta1_error / len(targets)
            theta2_avg_error += theta2_error / len(targets)

    keypoints_avg_error /= num_files

    position_avg_error /= num_files
    orientation_avg_error /= num_files
    theta1_avg_error /= num_files
    theta2_avg_error /= num_files

    for i in range(len(keypoints_avg_error)):
        print(f"Keypoint {i} average error: {keypoints_avg_error[i]:.2f}")
    print(f"All Keypoints average error: {np.mean(keypoints_avg_error):.2f}")

    print()
    print(f"Position average error: {position_avg_error:.2f}")
    print(f"Orientation average error: {orientation_avg_error:.3f}")
    print(f"Theta1 average error: {theta1_avg_error:.2f}")
    print(f"Theta2 average error: {theta2_avg_error:.2f}")
