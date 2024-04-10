import json
import os

import git
import numpy as np
from mayavi.core.ui.mayavi_scene import MayaviScene
from mayavi.tools.mlab_scene_model import MlabSceneModel
from traits.api import HasTraits, Int, Button, Instance, on_trait_change, Str
from traitsui.api import View, Item, HGroup
from traitsui.editors.range_editor import RangeEditor
from traitsui.group import VGroup
from traitsui.item import Spring
from tvtk.pyface.scene_editor import SceneEditor

from keypoints.keypoint_calculations import calc_targets_np
from utils.preprocessing import adjust_black_white_levels
from utils.preprocessing import rescale_oct_to_norm
from utils.util import rotate_3d_points


def spinner(value, label, low, high):
    return Item(value, label=label, editor=RangeEditor(mode='spinner', is_float=False, low=low, high=high))


def keypoints_ui(num):
    return [
        spinner(f'x{num}', f'X{num}', 0, 300),
        spinner(f'y{num}', f'Y{num}', 0, 300),
        spinner(f'z{num}', f'Z{num}', 0, 300),
        Spring(springy=False, width=50),
        spinner(f'len{num}', f'Lengths{num}', 1, 300),
        Spring(springy=False, width=50),
        spinner(f'rx{num}', f'RX{num}', -180, 180),
        spinner(f'ry{num}', f'RY{num}', -180, 180),
        # spinner(f'rz{num}', f'RZ{num}', -180, 180),  # RZ is not needed as all lines can be defined with RX and RY
    ]


class Visualization(HasTraits):
    scene = Instance(MlabSceneModel, ())

    x0, y0, z0 = Int(0), Int(0), Int(0)
    x1, y1, z1 = Int(0), Int(0), Int(0)
    x2, y2, z2 = Int(0), Int(0), Int(0)

    len0 = Int(66)
    len1 = Int(201)
    len2 = Int(102)

    rx0, ry0, rz0 = Int(0), Int(0), Int(0)
    rx1, ry1, rz1 = Int(0), Int(0), Int(0)
    rx2, ry2, rz2 = Int(0), Int(0), Int(0)

    theta1 = Str("")
    theta2 = Str("")

    saveBtn = Button('Save')
    loadBtn = Button('Load')

    def __init__(self, path):
        HasTraits.__init__(self)

        self.commit_hash = git.Repo(search_parent_directories=True).head.object.hexsha
        self.data_path = path
        assert self.data_path.endswith(".npy")

        volume = self._load_npy()

        self.volume_shape = volume.shape

        # Create volume and keypoints plots
        white_voxel_coords = np.column_stack(np.where(volume > 0))
        white_voxel_values = volume[white_voxel_coords[:, 0], white_voxel_coords[:, 1], white_voxel_coords[:, 2]]
        self.volume_plot = self.scene.mlab.points3d(
            white_voxel_coords[:, 0], white_voxel_coords[:, 1], white_voxel_coords[:, 2], white_voxel_values,
            mode="point"
        )

        keypoints = self._get_keypoints()
        self.points_plot = self.scene.mlab.points3d(
            keypoints[:, 0], keypoints[:, 1], keypoints[:, 2], color=(0, 1, 0), mode='sphere', scale_factor=5
        )

        self.line0 = self.scene.mlab.plot3d([0, 0], [0, 0], [0, 0], color=(1, 0, 0))
        self.line1 = self.scene.mlab.plot3d([0, 0], [0, 0], [0, 0], color=(1, 1, 0))
        self.line2 = self.scene.mlab.plot3d([0, 0], [0, 0], [0, 0], color=(0, 0, 1))

        self.text = self.scene.mlab.text(0.01, 0.01, self.data_path, width=0.3, line_width=0.1, color=(0, 0, 1))

        self.scene.mlab.outline(extent=[0, volume.shape[0], 0, volume.shape[1], 0, volume.shape[2]], color=(1, 1, 1))
        self.scene.background = (0, 0, 0)

        self._load_metadata()

    @on_trait_change('scene.activated')
    def _setup(self):
        self.scene.mlab.view(azimuth=0, elevation=180)

    @on_trait_change('x0, y0, z0, len0, rx0, ry0, rz0, '
                     'x1, y1, z1, len1, rx1, ry1, rz1, '
                     'x2, y2, z2, len2, rx2, ry2, rz2')
    def update_plot(self):
        keypoints = self._get_keypoints()
        self.points_plot.mlab_source.trait_set(x=keypoints[:, 0], y=keypoints[:, 1], z=keypoints[:, 2])
        self.update_lines(keypoints)
        self.update_thetas(keypoints)

    def update_lines(self, keypoints):
        kp0, kp1 = keypoints[0], keypoints[1]
        self.line0.mlab_source.trait_set(x=[kp0[0], kp1[0]], y=[kp0[1], kp1[1]], z=[kp0[2], kp1[2]])

        kp2, kp3 = keypoints[2], keypoints[3]
        self.line1.mlab_source.trait_set(x=[kp2[0], kp3[0]], y=[kp2[1], kp3[1]], z=[kp2[2], kp3[2]])

        kp4, kp5 = keypoints[4], keypoints[5]
        self.line2.mlab_source.trait_set(x=[kp4[0], kp5[0]], y=[kp4[1], kp5[1]], z=[kp4[2], kp5[2]])

    def update_thetas(self, keypoints):
        _, _, theta1, theta2 = calc_targets_np(keypoints)
        self.theta1 = f"Theta1: {int(theta1)}"
        self.theta2 = f"Theta2: {int(theta2)}"

    def _get_keypoints(self):
        kp0 = np.array([self.x0, self.y0, self.z0], dtype=np.float32)
        kp1 = np.array([self.x0, self.y0, self.z0 + self.len0], dtype=np.float32)
        kp1 = rotate_3d_points([kp1], [self.rx0, self.ry0, self.rz0], center=kp0)[0]

        kp2 = np.array([self.x1, self.y1, self.z1], dtype=np.float32)
        kp3 = np.array([self.x1, self.y1, self.z1 + self.len1], dtype=np.float32)
        kp3 = rotate_3d_points([kp3], [self.rx1, self.ry1, self.rz1], center=kp2)[0]

        kp4 = np.array([self.x2, self.y2, self.z2], dtype=np.float32)
        kp5 = np.array([self.x2, self.y2, self.z2 + self.len2], dtype=np.float32)
        kp5 = rotate_3d_points([kp5], [self.rx2, self.ry2, self.rz2], center=kp4)[0]

        return np.array([kp0, kp1, kp2, kp3, kp4, kp5])

    @on_trait_change('saveBtn')
    def _save_metadata(self):
        data = {
            "link0": {
                "x": self.x0, "y": self.y0, "z": self.z0,
                "len": self.len0,
                "rx": self.rx0, "ry": self.ry0, "rz": self.rz0
            },
            "link1": {
                "x": self.x1, "y": self.y1, "z": self.z1,
                "len": self.len1,
                "rx": self.rx1, "ry": self.ry1, "rz": self.rz1
            },
            "link2": {
                "x": self.x2, "y": self.y2, "z": self.z2,
                "len": self.len2,
                "rx": self.rx2, "ry": self.ry2, "rz": self.rz2
            },
            "keypoints": self._get_keypoints().tolist(),
            "path": self.data_path,
            "volume_size": self.volume_shape,
            "commit_hash": self.commit_hash,
        }
        with open(self.data_path.replace(".npy", ".json"), "w") as f:
            json.dump(data, f)
        print(f"Saved metadata to {self.data_path.replace('.npy', '.json')}")

    @on_trait_change('loadBtn')
    def _load_metadata(self):
        if not self._is_annotated():
            return

        def load_link_data(link, old_volume_size, new_volume_size):
            x, y, z, length, rx, ry, rz = link["x"], link["y"], link["z"], link["len"], \
                link["rx"], link["ry"], link["rz"]

            start = np.array([x, y, z])
            end = np.array([x, y, z + length])

            start = np.round(start / old_volume_size * new_volume_size).astype(np.int32)
            end = np.round(end / old_volume_size * new_volume_size).astype(np.int32)

            length = np.round(np.linalg.norm(end - start)).astype(np.int32)

            return start[0], start[1], start[2], length, rx, ry, rz

        with (open(self.data_path.replace(".npy", ".json")) as f):
            data = json.load(f)

            link0 = data["link0"]
            link1 = data["link1"]
            link2 = data["link2"]

            volume_size = data["volume_size"]

            self.x0, self.y0, self.z0, self.len0, self.rx0, self.ry0, self.rz0 = \
                load_link_data(link0, volume_size, self.volume_shape)
            self.x1, self.y1, self.z1, self.len1, self.rx1, self.ry1, self.rz1 = \
                load_link_data(link1, volume_size, self.volume_shape)
            self.x2, self.y2, self.z2, self.len2, self.rx2, self.ry2, self.rz2 = \
                load_link_data(link2, volume_size, self.volume_shape)

    def _is_annotated(self):
        return os.path.exists(self.data_path.replace(".npy", ".json"))

    def _load_npy(self):
        vol_np = np.load(self.data_path)

        vol_np = np.transpose(vol_np, (2, 0, 1))  # height, depth, width -> width, height, depth
        vol_np = np.flip(vol_np, axis=1)

        vol_np = vol_np / 255.0
        vol_np = rescale_oct_to_norm(vol_np, target_depth_resolution=300)
        vol_np = (vol_np * 255.0).astype(np.uint8)

        vol_np = adjust_black_white_levels(vol_np, 130, 160)

        vol_np[:, -10:, :] = 0  # Remove the noise at the top of volume
        # vol_np[:, :60, :] = 0  # Remove the noise at the bot of volume

        return vol_np

    view = View(
        Item('scene', editor=SceneEditor(scene_class=MayaviScene), height=950, width=1900, show_label=False),
        VGroup(
            HGroup('_', *keypoints_ui(0),
                   Spring(springy=False, width=100), Item('theta1', show_label=False, style='readonly'),
                   Spring(springy=False, width=100), Item('theta2', show_label=False, style='readonly')),
            HGroup('_', *keypoints_ui(1),
                   Spring(springy=False, width=100), Item('loadBtn', show_label=False, label='')),
            HGroup('_', *keypoints_ui(2),
                   Spring(springy=False, width=100), Item('saveBtn', show_label=False, label='')),
        ),
        resizable=True,
    )


if __name__ == "__main__":
    import time

    start = time.time()

    filepath = "C:/Data/OCT/ISMR 2023-10-01/bot_1_downsample/set10_1_138.npy"
    visualization = Visualization(filepath)
    visualization.configure_traits()

    end = time.time()
    elapsed_mins = (end - start) / 60
    print(f"Execution time: {elapsed_mins:.2f} minutes")

    with open("labeling_time_keypoints.txt", "a") as f:
        f.write(f"{elapsed_mins:.2f} - {filepath}\n")
