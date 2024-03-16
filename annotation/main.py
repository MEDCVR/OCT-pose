import numpy as np
from mayavi.core.ui.mayavi_scene import MayaviScene
from mayavi.tools.mlab_scene_model import MlabSceneModel
from traits.api import HasTraits, Range, Bool, Float, Instance, on_trait_change
from traitsui.api import View, Item, HGroup
from tvtk.pyface.scene_editor import SceneEditor

from keypoints.keypoint_model import get_keypoints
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

    def __init__(self, volume_path, stl_mesh_min, stl_mesh_max):
        HasTraits.__init__(self)

        self.stl_mesh_min = stl_mesh_min
        self.stl_mesh_max = stl_mesh_max

        volume = np.load(volume_path).astype(np.float64)
        self.volume_shape = volume.shape

        white_voxel_coords = np.column_stack(np.where(volume > 0))
        self.volume_plot = self.scene.mlab.points3d(
            white_voxel_coords[:, 0], white_voxel_coords[:, 1], white_voxel_coords[:, 2], mode="point"
        )

        keypoints = self._get_keypoints()
        self.points_plot = self.scene.mlab.points3d(
            keypoints[:, 0], keypoints[:, 1], keypoints[:, 2], color=(0, 1, 0), mode='sphere', scale_factor=5
        )

        self.scene.mlab.outline(extent=[0, volume.shape[0], 0, volume.shape[1], 0, volume.shape[2]], color=(1, 1, 1))
        self.scene.background = (0, 0, 0)

    @on_trait_change('scene.activated')
    def _setup(self):
        self.scene.mlab.view(azimuth=0, elevation=180)

    @on_trait_change('left,bending,opening,x,y,z')
    def update_plot(self):
        keypoints = self._get_keypoints()
        self.points_plot.mlab_source.trait_set(
            x=keypoints[:, 0], y=keypoints[:, 1], z=keypoints[:, 2]
        )

    def _get_keypoints(self):
        gripper_origin = [self.x, self.y, self.z]
        keypoints = get_keypoints(-self.bending if self.left else self.bending, self.opening)
        keypoints = rotate_3d_points(keypoints, [0, 0, 180], gripper_origin)
        keypoints = keypoints + np.array(gripper_origin)
        keypoints = rescale_keypoints(keypoints, self.stl_mesh_min, self.stl_mesh_max, self.volume_shape)
        keypoints = flip_keypoints(keypoints, self.volume_shape, axis=0)
        return keypoints

    # the layout of the dialog created
    view = View(
        Item('scene', editor=SceneEditor(scene_class=MayaviScene), height=600, width=600, show_label=False),
        HGroup('_', 'left', 'bending', 'opening', 'x', 'y', 'z'),
        resizable=True,
    )


if __name__ == "__main__":
    from stl import mesh

    stl_file_path = "C:/Data/OCT/STLs/w2_f2.STL"
    stl_mesh = mesh.Mesh.from_file(stl_file_path)
    visualization = Visualization("volume.npy", stl_mesh.min_, stl_mesh.max_)
    visualization.configure_traits()
