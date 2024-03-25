import git
import numpy as np
from mayavi.core.ui.mayavi_scene import MayaviScene
from mayavi.tools.mlab_scene_model import MlabSceneModel
from scipy.ndimage import zoom
from traits.api import HasTraits, Int, Instance, on_trait_change
from traitsui.api import View, Item, HGroup
from traitsui.editors.range_editor import RangeEditor
from tvtk.pyface.scene_editor import SceneEditor

from utils.preprocessing import adjust_black_white_levels
from utils.util import rotate_3d_points


class Visualization(HasTraits):
    scene = Instance(MlabSceneModel, ())

    x = Int(0)
    y = Int(0)
    z = Int(0)

    w = Int(10)
    h = Int(10)
    d = Int(10)

    rx = Int(0)
    ry = Int(0)
    rz = Int(0)

    def __init__(self, path):
        HasTraits.__init__(self)

        # TODO:
        #  - if stl_path is a directory, process STLs one by one.
        #  - Add file selector (e.g. by index)

        self.commit_hash = git.Repo(search_parent_directories=True).head.object.hexsha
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
            white_voxel_coords[:, 0], white_voxel_coords[:, 1], white_voxel_coords[:, 2], white_voxel_values,
            mode="point"
        )

        vertices = self._get_vertices()
        faces = [
            (0, 1, 2), (0, 2, 3),  # Bottom face
            (4, 5, 6), (4, 6, 7),  # Top face
            (0, 1, 5), (0, 5, 4),  # Side face 1
            (1, 2, 6), (1, 6, 5),  # Side face 2
            (2, 3, 7), (2, 7, 6),  # Side face 3
            (3, 0, 4), (3, 4, 7),  # Side face 4
        ]
        self.bbox = self.scene.mlab.triangular_mesh(vertices[:, 0], vertices[:, 1], vertices[:, 2], faces,
                                                    color=(1, 0, 0), opacity=0.3)

        self.text = self.scene.mlab.text(0.01, 0.01, self.data_path, width=0.3, line_width=0.1, color=(0, 0, 1))

        self.scene.mlab.outline(extent=[0, volume.shape[0], 0, volume.shape[1], 0, volume.shape[2]], color=(1, 1, 1))
        self.scene.background = (0, 0, 0)

    @on_trait_change('scene.activated')
    def _setup(self):
        self.scene.mlab.view(azimuth=0, elevation=180)

    @on_trait_change('x,y,z,w,h,d,rx,ry,rz')
    def update_plot(self):
        vertices = self._get_vertices()
        self.bbox.mlab_source.trait_set(x=vertices[:, 0], y=vertices[:, 1], z=vertices[:, 2])

    def _get_vertices(self):
        x_min, x_max, y_min, y_max, z_min, z_max = \
            self.x, self.x + self.w, self.y, self.y + self.h, self.z, self.z + self.d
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
        vertices = rotate_3d_points(vertices, [self.rx, self.ry, self.rz], [self.x, self.y, self.z])
        return vertices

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

        vol_np[:, -10:, :] = 0  # Remove the noise at the top of volume
        # vol_np[:, :60, :] = 0  # Remove the noise at the bot of volume

        return vol_np

    view = View(
        Item('scene', editor=SceneEditor(scene_class=MayaviScene), height=1000, width=1900, show_label=False),
        HGroup(
            '_',
            Item('x', label='X', editor=RangeEditor(mode='spinner', is_float=False, low=0, high=300)),
            Item('y', label='Y', editor=RangeEditor(mode='spinner', is_float=False, low=0, high=300)),
            Item('z', label='Z', editor=RangeEditor(mode='spinner', is_float=False, low=0, high=300)),
            Item('w', label='Width', editor=RangeEditor(mode='spinner', is_float=False, low=0, high=300)),
            Item('h', label='Height', editor=RangeEditor(mode='spinner', is_float=False, low=0, high=300)),
            Item('d', label='Depth', editor=RangeEditor(mode='spinner', is_float=False, low=0, high=300)),
            Item('rx', label='RX', editor=RangeEditor(mode='spinner', is_float=False, low=-180, high=180)),
            Item('ry', label='RY', editor=RangeEditor(mode='spinner', is_float=False, low=-180, high=180)),
            Item('rz', label='RZ', editor=RangeEditor(mode='spinner', is_float=False, low=-180, high=180)),
        ),
        resizable=True,
    )


if __name__ == "__main__":
    visualization = Visualization("C:/Data/OCT/ISMR 2023-10-01/bot_1_downsample/set1_1_175.npy")
    visualization.configure_traits()
