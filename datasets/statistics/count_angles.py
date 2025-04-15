import os
import json
import math
import numpy as np
import matplotlib.pyplot as plt

def compute_theta1(keypoints):
    # Expects keypoints as a list of lists with at least 4 points
    kp = np.array(keypoints, dtype=float)
    if kp.shape[0] < 4:
        return None
    v1 = kp[1] - kp[0]
    v2 = kp[3] - kp[2]
    norm1 = np.linalg.norm(v1)
    norm2 = np.linalg.norm(v2)
    if norm1 == 0 or norm2 == 0:
        return None
    cosine_angle = np.dot(v1, v2) / (norm1 * norm2)
    cosine_angle = np.clip(cosine_angle, -1.0, 1.0)
    angle = math.degrees(math.acos(cosine_angle))
    return angle

def main():
    labels_dir = r"E:\pose-estimation\samples\train_labels"
    theta1_angles = []
    
    for root, dirs, files in os.walk(labels_dir):
        for file in files:
            if file.endswith(".json"):
                filepath = os.path.join(root, file)
                with open(filepath, 'r') as f:
                    try:
                        data = json.load(f)
                    except json.JSONDecodeError:
                        continue
                    keypoints = data.get("keypoints")
                    if keypoints is None:
                        continue
                    angle = compute_theta1(keypoints)
                    if angle is not None:
                        theta1_angles.append(angle)
    
    if not theta1_angles:
        print("No theta1 angles computed.")
        return
    
    theta1_angles = np.array(theta1_angles)
    print(f"Computed {len(theta1_angles)} theta1 angles.")
    
    # Plot a histogram of all theta1 angles
    plt.figure(figsize=(10, 6))
    plt.hist(theta1_angles, bins=30, color='skyblue', edgecolor='black')
    plt.xlabel("Theta1 Angle (degrees)")
    plt.ylabel("Frequency")
    plt.title("Histogram of Theta1 Angles from Train Labels")
    plt.tight_layout()
    plt.show()

if __name__ == '__main__':
    main()
