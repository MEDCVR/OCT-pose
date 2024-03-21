import json
import os
import makepath
import git
import numpy as np
from mayavi.core.ui.mayavi_scene import MayaviScene
from mayavi.tools.mlab_scene_model import MlabSceneModel
from scipy.ndimage import zoom
from traits.api import HasTraits, Range, Bool, Float, Button, Instance, on_trait_change
from traitsui.api import View, Item, HGroup
from tvtk.pyface.scene_editor import SceneEditor

from keypoints.keypoint_model import get_keypoints
from utils.preprocessing import adjust_black_white_levels
from utils.stl_to_oct import rescale_keypoints
from utils.util import rotate_3d_points


class Visualization(HasTraits):
    scene = Instance(MlabSceneModel, ())

    left = Bool(True)
    bending = Range(0, 100, 0)
    opening = Range(0, 90, 0)

    x = Float(0.0)
    y = Float(0.0)
    z = Float(0.0)

    x_rot = Range(-180, 180, 0)
    y_rot = Range(-180, 180, 0)
    z_rot = Range(-180, 180, 0)

    saveBtn = Button('Save')
    loadBtn = Button('Load')

    def __init__(self, path):
        HasTraits.__init__(self)

        # TODO:
        #  - if stl_path is a directory, process STLs one by one.
        #  - Add file selector (e.g. by index)

        #self.commit_hash = git.Repo(search_parent_directories=True).head.object.hexsha
        self.data_path = path

        # The following hardcoded keypoint_min and keypoint_max were extracted from an STL file.
        # stl_mesh = mesh.Mesh.from_file(path)
        # self.keypoint_min = stl_mesh.min_
        # self.keypoint_max = stl_mesh.max_
        self.keypoint_min = np.array([0.06, 0.076, 0.03])
        self.keypoint_max = np.array([17.46, 10.87, 26.16])

        volume = self._load_npy()

        self.volume_shape = volume.shape

        # Create volume and keypoints plots
        white_voxel_coords = np.column_stack(np.where(volume > 0))
        white_voxel_values = volume[white_voxel_coords[:, 0], white_voxel_coords[:, 1], white_voxel_coords[:, 2]]
        self.volume_plot = self.scene.mlab.points3d(
            white_voxel_coords[:, 0], white_voxel_coords[:, 1], white_voxel_coords[:, 2], white_voxel_values, mode="point"
        )

        keypoints = self._get_keypoints()
        self.points_plot = self.scene.mlab.points3d(
            keypoints[:, 0], keypoints[:, 1], keypoints[:, 2], color=(0, 1, 0), mode='sphere', scale_factor=5
        )

        self.text = self.scene.mlab.text(0.01, 0.01, self.data_path, width=0.3, line_width=0.1, color=(0, 0, 1))

        self.scene.mlab.outline(extent=[0, volume.shape[0], 0, volume.shape[1], 0, volume.shape[2]], color=(1, 1, 1))
        self.scene.background = (0, 0, 0)

        self._load_metadata()

    @on_trait_change('scene.activated')
    def _setup(self):
        self.scene.mlab.view(azimuth=0, elevation=180)

    @on_trait_change('left,bending,opening,x,y,z,x_rot,y_rot,z_rot')
    def update_plot(self):
        keypoints = self._get_keypoints()
        self.points_plot.mlab_source.trait_set(x=keypoints[:, 0], y=keypoints[:, 1], z=keypoints[:, 2])

    def _get_keypoints(self):
        keypoints = get_keypoints(self.bending if self.left else -self.bending, self.opening)
        keypoints = rescale_keypoints(keypoints, self.keypoint_min, self.keypoint_max, self.volume_shape)
        gripper_origin = [self.x, self.y, self.z]
        keypoints = keypoints + np.array(gripper_origin)
        keypoints = rotate_3d_points(keypoints, [0, 0, 180], gripper_origin)
        keypoints = rotate_3d_points(keypoints, [self.x_rot, self.y_rot, self.z_rot], gripper_origin)
        return keypoints

    @on_trait_change('saveBtn')
    def _save_metadata(self):
        assert self.data_path.endswith(".npy")
        data = {
            "bending": self.bending if self.left else -self.bending,
            "opening": self.opening,
            "x": self.x / self.volume_shape[0],
            "y": self.y / self.volume_shape[1],
            "z": self.z / self.volume_shape[2],
            "x_rot": self.x_rot,
            "y_rot": self.y_rot,
            "z_rot": self.z_rot,
            "path": self.data_path,
            #"commit_hash": self.commit_hash,
        }
        with open(self.data_path.replace(".npy", ".json"), "w") as f:
            json.dump(data, f)
        print(f"Saved metadata to {self.data_path.replace('.npy', '.json')}")

    @on_trait_change('loadBtn')
    def _load_metadata(self):
        if not self._is_annotated():
            return
        # TODO: this is a bit inefficient because update of every property would cause UI to re-render.
        #  Instead we should update once at the very end when all properties are set.
        assert self.data_path.endswith(".npy")
        with open(self.data_path.replace(".npy", ".json")) as f:
            data = json.load(f)
            self.left = data["bending"] >= 0
            self.bending = abs(data["bending"])
            self.opening = data["opening"]
            self.x = data["x"] * self.volume_shape[0]
            self.y = data["y"] * self.volume_shape[1]
            self.z = data["z"] * self.volume_shape[2]
            self.x_rot = data["x_rot"]
            self.y_rot = data["y_rot"]
            self.z_rot = data["z_rot"]

    def _is_annotated(self):
        assert self.data_path.endswith(".npy")
        return os.path.exists(self.data_path.replace(".npy", ".json"))

    def _load_npy(self):
        VOXEL_DEPTH = 13.481
        VOXEL_HEIGHT = 9.375
        VOXEL_WIDTH = 15.876

        vol_np = np.load(self.data_path)
        vol_np = adjust_black_white_levels(vol_np, 130, 160)

        old_shape = vol_np.shape
        new_shape = old_shape * np.array([VOXEL_HEIGHT, VOXEL_DEPTH, VOXEL_WIDTH]) / 10
        vol_np = zoom(vol_np, new_shape / old_shape, order=3)

        # TODO: perhaps we should save a copy of the volume which we were annotating?
        #  Otherwise, we might forget we did the following transformations.
        vol_np = np.transpose(vol_np, (2, 0, 1))
        vol_np = np.flip(vol_np, axis=1)

        return vol_np

    view = View(
        Item('scene', editor=SceneEditor(scene_class=MayaviScene), height=1000, width=1900, show_label=False),
        HGroup('_', 'left', 'bending', 'opening', 'x', 'y', 'z', 'x_rot', 'y_rot', 'z_rot', 'saveBtn', 'loadBtn'),
        resizable=True,
    )


if __name__ == "__main__":
    visualization = Visualization("C:\\Users\\Micro Lab ML\\Desktop\\Erik\\OCT Project\\pose\\ISMR Data\\bot_1_downsample\\set10_1.npy")
    visualization.configure_traits()
