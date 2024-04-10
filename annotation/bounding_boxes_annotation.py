import json
import os

import git
import numpy as np
from mayavi.core.ui.mayavi_scene import MayaviScene
from mayavi.tools.mlab_scene_model import MlabSceneModel
from traits.api import HasTraits, Int, Instance, on_trait_change, Button, Str
from traitsui.api import Spring
from traitsui.api import View, Item, HGroup
from traitsui.editors.range_editor import RangeEditor
from traitsui.group import VGroup
from tvtk.pyface.scene_editor import SceneEditor

from keypoints.keypoint_calculations import calc_angle_between_vectors_np
from utils.preprocessing import adjust_black_white_levels
from utils.preprocessing import rescale_oct_to_norm
from utils.util import rotate_3d_points


def spinner(value, label, low, high):
    return Item(value, label=label, editor=RangeEditor(mode='spinner', is_float=False, low=low, high=high))


def bbox_ui(num):
    return [
        spinner(f'x{num}', f'X{num}', 0, 300),
        spinner(f'y{num}', f'Y{num}', 0, 300),
        spinner(f'z{num}', f'Z{num}', 0, 300),
        Spring(springy=False, width=50),
        spinner(f'w{num}', f'Width{num}', 0, 300),
        spinner(f'h{num}', f'Height{num}', 0, 300),
        spinner(f'd{num}', f'Depth{num}', 0, 300),
        Spring(springy=False, width=50),
        spinner(f'rx{num}', f'RX{num}', -180, 180),
        spinner(f'ry{num}', f'RY{num}', -180, 180),
        spinner(f'rz{num}', f'RZ{num}', -180, 180),
    ]


# noinspection PyTypeChecker
class Visualization(HasTraits):
    scene = Instance(MlabSceneModel, ())

    x0, y0, z0 = Int(0), Int(0), Int(0)
    x1, y1, z1 = Int(0), Int(0), Int(0)
    x2, y2, z2 = Int(0), Int(0), Int(0)

    w0, h0, d0 = Int(10), Int(10), Int(10)
    w1, h1, d1 = Int(10), Int(10), Int(10)
    w2, h2, d2 = Int(10), Int(10), Int(10)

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

        faces = [
            (0, 1, 2), (0, 2, 3),  # Bottom face
            (4, 5, 6), (4, 6, 7),  # Top face
            (0, 1, 5), (0, 5, 4),  # Side face 1
            (1, 2, 6), (1, 6, 5),  # Side face 2
            (2, 3, 7), (2, 7, 6),  # Side face 3
            (3, 0, 4), (3, 4, 7),  # Side face 4
        ]

        vertices0 = self._get_vertices(self.x0, self.y0, self.z0, self.w0, self.h0, self.d0,
                                       self.rx0, self.ry0, self.rz0)
        self.bbox0 = self.scene.mlab.triangular_mesh(vertices0[:, 0], vertices0[:, 1], vertices0[:, 2], faces,
                                                     color=(1, 0, 0), opacity=0.3)

        vertices1 = self._get_vertices(self.x1, self.y1, self.z1, self.w1, self.h1, self.d1,
                                       self.rx1, self.ry1, self.rz1)
        self.bbox1 = self.scene.mlab.triangular_mesh(vertices1[:, 0], vertices1[:, 1], vertices1[:, 2], faces,
                                                     color=(0, 1, 0), opacity=0.3)

        vertices2 = self._get_vertices(self.x2, self.y2, self.z2, self.w2, self.h2, self.d2,
                                       self.rx2, self.ry2, self.rz2)
        self.bbox2 = self.scene.mlab.triangular_mesh(vertices2[:, 0], vertices2[:, 1], vertices2[:, 2], faces,
                                                     color=(0, 0, 1), opacity=0.3)

        self.text = self.scene.mlab.text(0.01, 0.01, self.data_path, width=0.3, line_width=0.1, color=(0, 0, 1))

        self.scene.mlab.outline(extent=[0, volume.shape[0], 0, volume.shape[1], 0, volume.shape[2]], color=(1, 1, 1))
        self.scene.background = (0, 0, 0)

        self._load_metadata()

    @on_trait_change('scene.activated')
    def _setup(self):
        self.scene.mlab.view(azimuth=0, elevation=180)

    @on_trait_change('x0,y0,z0,w0,h0,d0,rx0,ry0,rz0')
    def update_plot0(self):
        vertices = self._get_vertices(self.x0, self.y0, self.z0, self.w0, self.h0, self.d0,
                                      self.rx0, self.ry0, self.rz0)
        self.bbox0.mlab_source.trait_set(x=vertices[:, 0], y=vertices[:, 1], z=vertices[:, 2])
        self.update_thetas()

    @on_trait_change('x1,y1,z1,w1,h1,d1,rx1,ry1,rz1')
    def update_plot1(self):
        vertices = self._get_vertices(self.x1, self.y1, self.z1, self.w1, self.h1, self.d1,
                                      self.rx1, self.ry1, self.rz1)
        self.bbox1.mlab_source.trait_set(x=vertices[:, 0], y=vertices[:, 1], z=vertices[:, 2])
        self.update_thetas()

    @on_trait_change('x2,y2,z2,w2,h2,d2,rx2,ry2,rz2')
    def update_plot2(self):
        vertices = self._get_vertices(self.x2, self.y2, self.z2, self.w2, self.h2, self.d2,
                                      self.rx2, self.ry2, self.rz2)
        self.bbox2.mlab_source.trait_set(x=vertices[:, 0], y=vertices[:, 1], z=vertices[:, 2])
        self.update_thetas()

    def update_thetas(self):
        theta1, theta2 = self.compute_thetas()
        self.theta1 = f"Theta1: {int(theta1)}"
        self.theta2 = f"Theta2: {int(theta2)}"

    def compute_thetas(self):
        bbox0_p0 = np.array([self.x0 + self.w0 / 2, self.y0 + self.h0 / 2, self.z0])
        bbox0_p1 = np.array([self.x0 + self.w0 / 2, self.y0 + self.h0 / 2, self.z0 + self.d0])
        bbox0_p0p1 = rotate_3d_points(np.array([bbox0_p0, bbox0_p1]), [self.rx0, self.ry0, self.rz0],
                                      [self.x0, self.y0, self.z0])
        bbox0_vector = bbox0_p0p1[1] - bbox0_p0p1[0]
        bbox0_vector /= np.linalg.norm(bbox0_vector)

        bbox1_p0 = np.array([self.x1 + self.w1 / 2, self.y1 + self.h1 / 2, self.z1])
        bbox1_p1 = np.array([self.x1 + self.w1 / 2, self.y1 + self.h1 / 2, self.z1 + self.d1])
        bbox1_p0p1 = rotate_3d_points(np.array([bbox1_p0, bbox1_p1]), [self.rx1, self.ry1, self.rz1],
                                      [self.x1, self.y1, self.z1])
        bbox1_vector = bbox1_p0p1[1] - bbox1_p0p1[0]
        bbox1_vector /= np.linalg.norm(bbox1_vector)

        bbox2_p0 = np.array([self.x2 + self.w2 / 2, self.y2 + self.h2 / 2, self.z2])
        bbox2_p1 = np.array([self.x2 + self.w2 / 2, self.y2 + self.h2 / 2, self.z2 + self.d2])
        bbox2_p0p1 = rotate_3d_points(np.array([bbox2_p0, bbox2_p1]), [self.rx2, self.ry2, self.rz2],
                                      [self.x2, self.y2, self.z2])
        bbox2_vector = bbox2_p0p1[1] - bbox2_p0p1[0]
        bbox2_vector /= np.linalg.norm(bbox2_vector)

        theta1 = calc_angle_between_vectors_np(bbox0_vector, bbox1_vector)
        theta2 = calc_angle_between_vectors_np(bbox1_vector, bbox2_vector)

        return theta1, theta2

    @staticmethod
    def _get_vertices(x, y, z, w, h, d, rx, ry, rz):
        w_half, h_half = w / 2, h / 2
        x_min, x_max, y_min, y_max, z_min, z_max = x - w_half, x + w_half, y - h_half, y + h_half, z, z + d
        vertices = np.array([
            [x_min, y_min, z_min],
            [x_max, y_min, z_min],
            [x_max, y_max, z_min],
            [x_min, y_max, z_min],
            [x_min, y_min, z_max],
            [x_max, y_min, z_max],
            [x_max, y_max, z_max],
            [x_min, y_max, z_max],
        ])
        vertices = rotate_3d_points(vertices, [rx, ry, rz], [x, y, z])
        return vertices

    @on_trait_change('saveBtn')
    def _save_metadata(self):
        data = {
            "bbox0": {
                "x": self.x0, "y": self.y0, "z": self.z0,
                "w": self.w0, "h": self.h0, "d": self.d0,
                "rx": self.rx0, "ry": self.ry0, "rz": self.rz0,
            },
            "bbox1": {
                "x": self.x1, "y": self.y1, "z": self.z1,
                "w": self.w1, "h": self.h1, "d": self.d1,
                "rx": self.rx1, "ry": self.ry1, "rz": self.rz1,
            },
            "bbox2": {
                "x": self.x2, "y": self.y2, "z": self.z2,
                "w": self.w2, "h": self.h2, "d": self.d2,
                "rx": self.rx2, "ry": self.ry2, "rz": self.rz2,
            },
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

        def load_bbox_data(bbox, old_volume_size, new_volume_size):
            x, y, z, w, h, d, rx, ry, rz = bbox["x"], bbox["y"], bbox["z"], bbox["w"], bbox["h"], bbox["d"], \
                bbox["rx"], bbox["ry"], bbox["rz"]

            coords = np.array([x, y, z])
            coords = np.round(coords / old_volume_size * new_volume_size).astype(np.int32)

            start = np.array([x - w / 2, y - h / 2, z]) / old_volume_size * new_volume_size
            end = np.array([x + w / 2, y + h / 2, z + d]) / old_volume_size * new_volume_size
            w, h, d = np.round(end - start).astype(np.int32)

            return coords[0], coords[1], coords[2], w, h, d, rx, ry, rz

        with open(self.data_path.replace(".npy", ".json")) as f:
            data = json.load(f)

            bbox0 = data["bbox0"]
            bbox1 = data["bbox1"]
            bbox2 = data["bbox2"]

            volume_size = data["volume_size"]

            self.x0, self.y0, self.z0, self.w0, self.h0, self.d0, self.rx0, self.ry0, self.rz0 = \
                load_bbox_data(bbox0, volume_size, self.volume_shape)
            self.x1, self.y1, self.z1, self.w1, self.h1, self.d1, self.rx1, self.ry1, self.rz1 = \
                load_bbox_data(bbox1, volume_size, self.volume_shape)
            self.x2, self.y2, self.z2, self.w2, self.h2, self.d2, self.rx2, self.ry2, self.rz2 = \
                load_bbox_data(bbox2, volume_size, self.volume_shape)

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
            HGroup('_', *bbox_ui(0),
                   Spring(springy=False, width=100), Item('theta1', show_label=False, style='readonly'),
                   Spring(springy=False, width=100), Item('theta2', show_label=False, style='readonly')),
            HGroup('_', *bbox_ui(1), Spring(springy=False, width=100), Item('loadBtn', show_label=False, label='')),
            HGroup('_', *bbox_ui(2), Spring(springy=False, width=100), Item('saveBtn', show_label=False, label='')),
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

    with open("labeling_time_bboxes.txt", "a") as f:
        f.write(f"{elapsed_mins:.2f} - {filepath}\n")
