import json
import os

import git
import numpy as np
from mayavi.core.ui.mayavi_scene import MayaviScene
from mayavi.tools.mlab_scene_model import MlabSceneModel
from stl import mesh
from traits.api import HasTraits, Range, Bool, Float, Button, Instance, on_trait_change
from traitsui.api import View, Item, HGroup
from tvtk.pyface.scene_editor import SceneEditor

from keypoints.keypoint_model import get_keypoints
from utils.stl_to_oct import convert_stl_to_volume, remove_corner_cubes
from utils.stl_to_oct import rescale_keypoints
from utils.util import rotate_3d_points, flip_keypoints


class Visualization(HasTraits):
    scene = Instance(MlabSceneModel, ())

    left = Bool(True)
    bending = Range(0, 90, 0)
    opening = Range(0, 100, 0)

    x = Float(0.0)
    y = Float(0.0)
    z = Float(0.0)

    x_rot = Range(-180, 180, 0)
    y_rot = Range(-180, 180, 0)
    z_rot = Range(-180, 180, 0)

    saveBtn = Button('Save')

    def __init__(self, path):
        HasTraits.__init__(self)

        # TODO:
        #  - if stl_path is a directory, process STLs one by one.
        #  - Add file selector (e.g. by index)

        self.commit_hash = git.Repo(search_parent_directories=True).head.object.hexsha
        self.data_path = path

        # Load volume
        stl_mesh = mesh.Mesh.from_file(path)
        self.stl_mesh_min = stl_mesh.min_
        self.stl_mesh_max = stl_mesh.max_

        volume = convert_stl_to_volume(path, resolution=200)
        volume = remove_corner_cubes(volume)

        # volume = np.load(volume_path).astype(np.float64)

        self.volume_shape = volume.shape

        # Create volume and keypoints plots
        white_voxel_coords = np.column_stack(np.where(volume > 0))
        self.volume_plot = self.scene.mlab.points3d(
            white_voxel_coords[:, 0], white_voxel_coords[:, 1], white_voxel_coords[:, 2], mode="point"
        )

        keypoints = self._get_keypoints()
        self.points_plot = self.scene.mlab.points3d(
            keypoints[:, 0], keypoints[:, 1], keypoints[:, 2], color=(0, 1, 0), mode='sphere', scale_factor=5
        )

        self.text = self.scene.mlab.text(0.01, 0.01, self.data_path, width=0.2, line_width=0.1, color=(0, 0, 1))

        self.scene.mlab.outline(extent=[0, volume.shape[0], 0, volume.shape[1], 0, volume.shape[2]], color=(1, 1, 1))
        self.scene.background = (0, 0, 0)

        if self._is_annotated():
            self._load_metadata()

    @on_trait_change('scene.activated')
    def _setup(self):
        self.scene.mlab.view(azimuth=0, elevation=180)

    @on_trait_change('left,bending,opening,x,y,z,x_rot,y_rot,z_rot')
    def update_plot(self):
        keypoints = self._get_keypoints()
        self.points_plot.mlab_source.trait_set(x=keypoints[:, 0], y=keypoints[:, 1], z=keypoints[:, 2])

    def _get_keypoints(self):
        gripper_origin = [self.x, self.y, self.z]
        keypoints = get_keypoints(-self.bending if self.left else self.bending, self.opening)
        keypoints = rotate_3d_points(keypoints, [0, 0, 180], gripper_origin)
        keypoints = rotate_3d_points(keypoints, [self.x_rot, self.y_rot, self.z_rot], gripper_origin)
        keypoints = keypoints + np.array(gripper_origin)
        keypoints = rescale_keypoints(keypoints, self.stl_mesh_min, self.stl_mesh_max, self.volume_shape)
        keypoints = flip_keypoints(keypoints, self.volume_shape, axis=0)
        return keypoints

    @on_trait_change('saveBtn')
    def _save_metadata(self):
        data = {
            "bending": self.bending if self.left else -self.bending,
            "opening": self.opening,
            "x": self.x,
            "y": self.y,
            "z": self.z,
            "x_rot": self.x_rot,
            "y_rot": self.y_rot,
            "z_rot": self.z_rot,
            "path": self.data_path,
            "commit_hash": self.commit_hash,
        }
        with open(self.data_path.replace(".STL", ".json"), "w") as f:
            json.dump(data, f)
        print(f"Saved metadata to {self.data_path.replace('.STL', '.json')}")

    def _load_metadata(self):
        # TODO: this is a bit inefficient because update of every property would cause UI to re-render.
        #  Instead we should update once at the very end when all properties are set.
        with open(self.data_path.replace(".STL", ".json")) as f:
            data = json.load(f)
            self.left = data["bending"] >= 0
            self.bending = abs(data["bending"])
            self.opening = data["opening"]
            self.x = data["x"]
            self.y = data["y"]
            self.z = data["z"]
            self.x_rot = data["x_rot"]
            self.y_rot = data["y_rot"]
            self.z_rot = data["z_rot"]

    def _is_annotated(self):
        return os.path.exists(self.data_path.replace(".STL", ".json"))

    view = View(
        Item('scene', editor=SceneEditor(scene_class=MayaviScene), height=1000, width=1900, show_label=False),
        HGroup('_', 'left', 'bending', 'opening', 'x', 'y', 'z', 'x_rot', 'y_rot', 'z_rot', 'saveBtn'),
        resizable=True,
    )


if __name__ == "__main__":
    visualization = Visualization("C:/Data/OCT/STLs/w2_f2.STL")
    visualization.configure_traits()
