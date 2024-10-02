from torch.utils.data import Subset
import numpy as np

def uniform_split(dataset, validation_size, corrupt_indices=None):
    if validation_size == 0:
        empty_dataset = Subset(dataset, [])
        if corrupt_indices:
            return Subset(dataset, [idx for idx in range(len(dataset)) if idx not in corrupt_indices]), empty_dataset
        return dataset, empty_dataset

    train_indices = []
    val_indices = []

    total_size = len(dataset)
    val_size = int(total_size * validation_size)
    val_every_nth = total_size // val_size

    for idx in range(len(dataset)):
        if corrupt_indices and idx in corrupt_indices:
            continue  # Skip corrupt indices
        if idx % val_every_nth == 0:
            val_indices.append(idx)
        else:
            train_indices.append(idx)

    train_dataset = Subset(dataset, train_indices)
    val_dataset = Subset(dataset, val_indices)

    return train_dataset, val_dataset

def pc_normalize(pc):
    centroid = np.mean(pc, axis=0)
    pc = pc - centroid
    m = np.max(np.sqrt(np.sum(pc**2, axis=1)))
    pc = pc / m
    return pc


def farthest_point_sample(point, npoint):
    """
    Input:
        xyz: pointcloud data, [N, D]
        npoint: number of samples
    Return:
        centroids: sampled pointcloud index, [npoint, D]
    """
    N, D = point.shape
    xyz = point[:,:3]
    centroids = np.zeros((npoint,))
    distance = np.ones((N,)) * 1e10
    farthest = np.random.randint(0, N)
    for i in range(npoint):
        centroids[i] = farthest
        centroid = xyz[farthest, :]
        dist = np.sum((xyz - centroid) ** 2, -1)
        mask = dist < distance
        distance[mask] = dist[mask]
        farthest = np.argmax(distance, -1)
    point = point[centroids.astype(np.int32)]
    return point


