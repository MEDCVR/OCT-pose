from abc import ABC, abstractmethod
import os 
import numpy as np

from datasets.real_dataset import RealDataset
from utils.preprocessing import flip_volume_and_keypoints


class Augmentation(ABC):
    @abstractmethod
    def __call__(self, volume, keypoints):
        pass


class RandomFlip(Augmentation):
    def __call__(self, volume, keypoints):
        return flip_volume_and_keypoints(volume, keypoints)


class RandomShift(Augmentation):
    def __init__(self, volume_size, out_of_view_tolerance_percentage=0.0, max_iterations=20_000):
        self.tolerance = out_of_view_tolerance_percentage
        self.max_iterations = max_iterations

        # self.noise = np.load(os.path.join(os.path.dirname(__file__), "noise.npy"))
        # self.noise = np.tile(self.noise, (
        #     int(np.ceil(volume_size[0] / self.noise.shape[0])),
        #     int(np.ceil(volume_size[1] / self.noise.shape[1])),
        #     int(np.ceil(volume_size[2] / self.noise.shape[2]))
        # ))
        #self.noise = self.noise[:volume_size[0], :volume_size[1], :volume_size[2]]

    def __call__(self, volume, keypoints):
        volume_size = np.array(volume.shape)
        min_allowed_coords = -volume_size * self.tolerance + 2
        max_allowed_coords = volume_size * (1 + self.tolerance) - 10
        #print("min and max coords: \n:", min_allowed_coords, max_allowed_coords)
        #print("keypoints min and max: \n ", keypoints.min(axis=0), "\n", keypoints.max(axis=0))
        #print(keypoints)
        min_x, min_y, min_z = keypoints.min(axis=0)
        #print("min x, y, z: ", min_x, min_y, min_z)
        max_x, max_y, max_z = keypoints.max(axis=0)
        #print("max x, y, z: ", max_x, max_y, max_z) 
        shift_amt = None
        for i in range(self.max_iterations):
            #print("random values: ", (min_allowed_coords[0], max_allowed_coords[0] - max_x))
            x = np.random.randint(min_allowed_coords[0], max_allowed_coords[0])
            y = np.random.randint(min_allowed_coords[1], max_allowed_coords[1])
            z = np.random.randint(min_allowed_coords[2], max_allowed_coords[2])

            keypoints += np.array([x, y, z])  # apply the shift

            # Check if two keypoints from same link are outside volume, if yes, undo last perturbation and return
            if (np.any((keypoints[0] > max_allowed_coords) & (keypoints[1] > max_allowed_coords)) |
                    np.any((keypoints[2] > max_allowed_coords) & (keypoints[3] > max_allowed_coords)) |
                    np.any((keypoints[4] > max_allowed_coords) & (keypoints[5] > max_allowed_coords)) |

                    np.any((keypoints[0] < min_allowed_coords) & (keypoints[1] < min_allowed_coords)) |
                    np.any((keypoints[2] < min_allowed_coords) & (keypoints[3] < min_allowed_coords)) |
                    np.any((keypoints[4] < min_allowed_coords) & (keypoints[5] < min_allowed_coords))):

                keypoints -= np.array([x, y, z])  # undo the shift
            else:
                print(f"[RandomShift] Shifted volume by {x, y, z}.")
                shift_amt = (x, y, z)
                return self.shift_volume(volume, x, y, z), keypoints, shift_amt

        print(f"[NORandomShift] Reached max iterations {self.max_iterations}. Returning original volume and keypoints.")
        return volume, keypoints, shift_amt

    def shift_volume(self, volume, x, y, z):
        total_shift = (x, y, z)
        volume = np.roll(volume, total_shift, axis=(0, 1, 2))

        # Fill the empty space with noise
        #np.random.shuffle(self.noise)
        if x > 0:
            volume[:x, :, :] = 0 #self.noise[:x, :, :]
        elif x < 0:
            volume[x:, :, :] = 0 #self.noise[x:volume.shape[0], :, :]
        if y > 0:
            volume[:, :y, :] = 0 #self.noise[:, :y, :]
        elif y < 0:
            volume[:, y:, :] = 0 #self.noise[:, y:volume.shape[1], :]
        if z > 0:
            volume[:, :, :z] = 0 #self.noise[:, :, :z]
        elif z < 0:
            volume[:, :, z:] = 0 #self.noise[:, :, z:volume.shape[2]]

        return volume


class RandomIntensity(Augmentation):
    def __init__(self, intensity_factor_low=0.8, intensity_factor_high=1.0):
        self.intensity_factor_low = intensity_factor_low
        self.intensity_factor_high = intensity_factor_high

    def __call__(self, volume, keypoints):
        intensity_factor = np.random.uniform(self.intensity_factor_low, self.intensity_factor_high)
        volume = volume * intensity_factor
        volume = np.clip(volume, 0.0, 1.0)
        return volume, keypoints


class RandomContrast(Augmentation):
    def __init__(self, contrast_factor_low=0.8, contrast_factor_high=1.2):
        self.contrast_factor_low = contrast_factor_low
        self.contrast_factor_high = contrast_factor_high

    def __call__(self, volume, keypoints):
        contrast_factor = np.random.uniform(self.contrast_factor_low, self.contrast_factor_high)
        mean_intensity = np.mean(volume)
        volume = (volume - mean_intensity) * contrast_factor + mean_intensity
        volume = np.clip(volume, 0.0, 1.0)
        return volume, keypoints


class RandomOcclusion(Augmentation):
    def __init__(self, occlusion_factor_low=0.1, occlusion_factor_high=0.4,
                 num_occlusions_low=0, num_occlusions_high=5, near_keypoint_probability=0.0):
        self.occlusion_factor_low = occlusion_factor_low
        self.occlusion_factor_high = occlusion_factor_high
        self.num_occlusions_low = num_occlusions_low
        self.num_occlusions_high = num_occlusions_high
        self.near_keypoint_probability = near_keypoint_probability

    def __call__(self, volume, keypoints):
        num_occlusions = np.random.randint(self.num_occlusions_low, self.num_occlusions_high + 1)
        for _ in range(num_occlusions):
            volume = self.generate_occlusion(volume, keypoints)
        return volume, keypoints

    def generate_occlusion(self, volume, keypoints):
        volume_size = np.array(volume.shape)
        occlusion_factor = np.random.uniform(self.occlusion_factor_low, self.occlusion_factor_high, size=3)
        occlusion_size = (volume_size * occlusion_factor).astype(np.int32)

        if np.random.rand() < self.near_keypoint_probability:
            occlusion_start = keypoints[np.random.randint(0, len(keypoints))].astype(np.int32)
            occlusion_start -= occlusion_size // 2  # center the occlusion around the keypoint
            occlusion_start += np.random.randint(-occlusion_size // 2, occlusion_size // 2)  # add some randomness
            occlusion_start = np.clip(occlusion_start, 0, volume_size - occlusion_size)  # make sure it's inside
        else:
            occlusion_start = np.random.randint(0, volume_size - occlusion_size)

        volume[
            occlusion_start[0]:occlusion_start[0] + occlusion_size[0],
            occlusion_start[1]:occlusion_start[1] + occlusion_size[1],
            occlusion_start[2]:occlusion_start[2] + occlusion_size[2]
        ] = 1.0

        # all voxels below the occlusion are set to 0
        volume[
            occlusion_start[0]:occlusion_start[0] + occlusion_size[0],
            :occlusion_start[1],
            occlusion_start[2]:occlusion_start[2] + occlusion_size[2]
        ] = 0.0

        return volume


if __name__ == '__main__':
    from utils.vis_util import visualize_volume

    ds = RealDataset(data_root='C:/Data/OCT/ISMR OCT Data - Downsampled', labels_dir='keypoints_anton')
    volume, keypoints = ds[np.random.randint(0, len(ds))]
    # visualize_volume(volume, keypoints)

    # volume0, keypoints = RandomShift(volume.shape)(volume, keypoints)
    # visualize_volume(volume0, keypoints)
    # volume1, keypoints = RandomIntensity()(volume, keypoints)
    # visualize_volume(volume1, keypoints)
    # volume2, keypoints = RandomContrast()(volume, keypoints)
    # visualize_volume(volume2, keypoints)
    volume3, keypoints = RandomOcclusion()(volume, keypoints)
    visualize_volume(volume3, keypoints)
