import json
import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
#import git
import numpy as np
from mayavi.core.ui.mayavi_scene import MayaviScene
from mayavi.tools.mlab_scene_model import MlabSceneModel
from traits.api import HasTraits, Int, Instance, on_trait_change, Button, Str
from traitsui.api import Spring
from traitsui.api import View, Item, HGroup
from traitsui.editors.range_editor import RangeEditor
from traitsui.group import VGroup
from tvtk.pyface.scene_editor import SceneEditor

from annotation.util import load_npy
from keypoints.keypoint_calculations import calc_targets_np
from utils.util import rotate_3d_points
# from v2v_pose_net.demo import predict




def spinner(value, label, low, high):
    return Item(value, label=label, editor=RangeEditor(mode='spinner', is_float=False, low=low, high=high))


def bbox_ui(num):
    return [
        spinner(f'x{num}', f'X{num}', -100, 400),
        spinner(f'y{num}', f'Y{num}', 0, 400),
        spinner(f'z{num}', f'Z{num}', -300, 400),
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

    w0, h0, d0 = Int(55), Int(44), Int(58)
    w1, h1, d1 = Int(52), Int(44), Int(159)
    w2, h2, d2 = Int(52), Int(22), Int(84)

    rx0, ry0, rz0 = Int(0), Int(0), Int(0)
    rx1, ry1, rz1 = Int(0), Int(0), Int(0)
    rx2, ry2, rz2 = Int(0), Int(0), Int(0)

    theta1 = Str("")
    theta2 = Str("")

    saveBtn = Button('Save')
    loadBtn = Button('Re-Load Metadata')

    def __init__(self, data_path, label_path, model_path=None, downsample=False, is_28_slices=True):
        HasTraits.__init__(self)

        #self.commit_hash = git.Repo(search_parent_directories=True).head.object.hexsha
        self.data_path = data_path
        self.label_path = label_path
        assert self.data_path.endswith(".npy")

        volume = load_npy(self.data_path, downsample=downsample, is_28_slices=is_28_slices)
        print("VOLUME SHAPE AFTER PREPROCESSING: ", volume.shape)
        os.makedirs(os.path.dirname(self.label_path), exist_ok=True)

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

        keypoints = self.get_keypoints()
        self.points_plot = self.scene.mlab.points3d(
            keypoints[:, 0], keypoints[:, 1], keypoints[:, 2], color=(0, 1, 0), mode='sphere', scale_factor=5
        )

        self.text = self.scene.mlab.text(0.01, 0.01, self.data_path, width=0.3, line_width=0.1, color=(0, 0, 1))

        self.scene.mlab.outline(extent=[0, volume.shape[0], 0, volume.shape[1], 0, volume.shape[2]], color=(1, 1, 1))
        self.scene.background = (0, 0, 0)

        if self._is_annotated():
            self._load_metadata()
        elif model_path is not None:
            pred_keypoints = predict(model_path, self.data_path) * volume.shape
            self.load_keypoints(pred_keypoints)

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
        keypoints = self.get_keypoints()
        self.points_plot.mlab_source.trait_set(x=keypoints[:, 0], y=keypoints[:, 1], z=keypoints[:, 2])

        _, _, theta1, theta2 = calc_targets_np(keypoints)
        self.theta1 = f"Theta1: {int(theta1)}"
        self.theta2 = f"Theta2: {int(theta2)}"

    def get_keypoints(self):
        bbox0_p0 = np.array([self.x0, self.y0, self.z0])
        bbox0_p1 = np.array([self.x0, self.y0, self.z0 + self.d0])
        bbox0_p0p1 = rotate_3d_points(np.array([bbox0_p0, bbox0_p1]), [self.rx0, self.ry0, self.rz0],
                                      [self.x0, self.y0, self.z0])

        bbox1_p0 = np.array([self.x1, self.y1, self.z1])
        bbox1_p1 = np.array([self.x1, self.y1, self.z1 + self.d1])
        bbox1_p0p1 = rotate_3d_points(np.array([bbox1_p0, bbox1_p1]), [self.rx1, self.ry1, self.rz1],
                                      [self.x1, self.y1, self.z1])

        bbox2_p0 = np.array([self.x2, self.y2, self.z2])
        bbox2_p1 = np.array([self.x2, self.y2, self.z2 + self.d2])
        bbox2_p0p1 = rotate_3d_points(np.array([bbox2_p0, bbox2_p1]), [self.rx2, self.ry2, self.rz2],
                                      [self.x2, self.y2, self.z2])

        return np.concatenate([bbox0_p0p1, bbox1_p0p1, bbox2_p0p1], axis=0)

    def load_keypoints(self, keypoints):
        def rotation_matrix_from_vectors(source, target):
            """
            Calculate the rotation matrix that aligns the source vector with the target vector.
            """
            source = source / np.linalg.norm(source)  # unit vector
            target = target / np.linalg.norm(target)  # unit vector
            v = np.cross(source, target)
            s = np.linalg.norm(v)
            c = np.dot(source, target)
            vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
            rotation_matrix = np.eye(3) + vx + np.dot(vx, vx) * ((1 - c) / (s ** 2))
            return rotation_matrix

        def rotation_angles_from_matrix(rotation_matrix):
            """
            Extract rotation angles from the rotation matrix.
            """
            rx = np.arctan2(rotation_matrix[2, 1], rotation_matrix[2, 2])
            ry = np.arctan2(-rotation_matrix[2, 0], np.sqrt(rotation_matrix[2, 1] ** 2 + rotation_matrix[2, 2] ** 2))
            rz = np.arctan2(rotation_matrix[1, 0], rotation_matrix[0, 0])
            return (np.round(np.degrees(rx)).astype(np.int32),
                    np.round(np.degrees(ry)).astype(np.int32),
                    np.round(np.degrees(rz).astype(np.int32)))

        def compute_rotation_angles(center, rotated_point, depth):
            point_before_rotation = center.copy()
            point_before_rotation[2] += depth
            rotation_matrix = rotation_matrix_from_vectors(point_before_rotation - center, rotated_point - center)
            return rotation_angles_from_matrix(rotation_matrix)

        self.x0, self.y0, self.z0 = np.round(keypoints[0]).astype(np.int32)
        self.x1, self.y1, self.z1 = np.round(keypoints[2]).astype(np.int32)
        self.x2, self.y2, self.z2 = np.round(keypoints[4]).astype(np.int32)

        self.rx0, self.ry0, self.rz0 = compute_rotation_angles(keypoints[0], keypoints[1], self.d0)
        self.rx1, self.ry1, self.rz1 = compute_rotation_angles(keypoints[2], keypoints[3], self.d1)
        self.rx2, self.ry2, self.rz2 = compute_rotation_angles(keypoints[4], keypoints[5], self.d2)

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
            "keypoints": self.get_keypoints().tolist(),
            "path": self.data_path,
            "volume_size": self.volume_shape,
            #"commit_hash": self.commit_hash,
        }
        with open(self.label_path, "w") as f:
            json.dump(data, f)
        print(f"Saved metadata to {self.label_path}")

    @on_trait_change('loadBtn')
    def _load_metadata(self):
        def load_bbox_data(bbox, old_volume_size, new_volume_size):
            x, y, z, w, h, d, rx, ry, rz = bbox["x"], bbox["y"], bbox["z"], bbox["w"], bbox["h"], bbox["d"], \
                bbox["rx"], bbox["ry"], bbox["rz"]

            coords = np.array([x, y, z])
            coords = np.round(coords / old_volume_size * new_volume_size).astype(np.int32)

            start = np.array([x - w / 2, y - h / 2, z]) / old_volume_size * new_volume_size
            end = np.array([x + w / 2, y + h / 2, z + d]) / old_volume_size * new_volume_size
            w, h, d = np.round(end - start).astype(np.int32)

            return coords[0], coords[1], coords[2], w, h, d, rx, ry, rz

        def open_file(label_file_path):
            with open(label_file_path) as f:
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
                
        if self._is_annotated():
            # Extract number from the path and decrement it
            path_without_ext, ext = os.path.splitext(self.label_path)
            match = re.search(r'(\d+)', path_without_ext)
            if match:
                num = int(match.group(1))
                new_num = num - 1
                new_path = re.sub(r'(\d+)', str(new_num), path_without_ext) + ext
                #new_path = new_path.replace('scan_', 'scan_0000') if new_num < 10 else new_path.replace('scan_', 'scan_000') # Remove after
                if os.path.exists(self.label_path):
                    open_file(self.label_path)

                elif os.path.exists(new_path):
                    open_file(new_path)
                    print(f"Using previous metadata: {new_path}")

                else:
                    print(f"No previous metadata found: {new_path} does not exist")
            else:
                print("No number found in path to decrement")
                open_file(self.label_path)
                return


    def _is_annotated(self):
        #return os.path.exists(self.label_path)
        return True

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
    import re
    

    start = time.time()

    dir_path = r"F:\PID-setup\data\samples left swing"
    data_path = r'C:\Users\Micro Lab ML\Desktop\Erik\OCT Project\pose\Data\all_val_data\July 2\mirror\6_preview.npy' #os.path.join(dir_path, "scan_63.npy")
    label_path =  r'C:\Users\Micro Lab ML\Desktop\Erik\OCT Project\pose\Data\all_val_labels_all\July 2\mirror\6.json' #os.path.join(dir_path, "bboxes_erik", os.path.basename(data_path).replace(".npy", ".json"))
    #r"C:\Users\Micro Lab ML\Desktop\Erik\OCT Project\pose\Data\gripper-motion\labels_all\elbow-motion\samples_87.json"
    model_path = None #'C:\\Users\\Micro Lab ML\\OneDrive - University of Toronto\\PhD Research\\OCT\\OCT ML Estimation\\Model weights\\ISMR_epoch400.pth'
    visualization = Visualization(data_path, label_path, 
                                  model_path=model_path, downsample=True, is_28_slices=True)
    visualization.configure_traits()

    end = time.time()
    elapsed_mins = (end - start) / 60
    print(f"Execution time: {elapsed_mins:.2f} minutes")

    with open("labeling_time_bboxes.txt", "a") as f:
        f.write(f"{elapsed_mins:.2f} - {data_path}\n")

    # dir_path = "C:/Data/OCT/ISMR OCT Data - Downsampled/Bot1"
    # data_path = os.path.join(dir_path, "set7_1.npy")
    # label_path = os.path.join(dir_path, "bboxes_nirmal", os.path.basename(data_path).replace(".npy", ".json"))
    #
    # with open(label_path) as f:
    #     data = json.load(f)
    #     keypoints_a = np.array(data["keypoints"])
    # with open(label_path.replace("_nirmal", "")) as f:
    #     data = json.load(f)
    #     keypoints = np.array(data["keypoints"])
    # targets_a = calc_targets_np(keypoints_a)
    # targets = calc_targets_np(keypoints)
    #
    # print("Targets A", targets_a)
    # print("Targets B", targets)
    #
    # print(f"Position error: {np.abs(np.linalg.norm(targets[0] - targets_a[0])):.2f}")
    # print(f"Orientation error: {np.abs(np.linalg.norm(targets[1] - targets_a[1])):.2f}")
    # print(f"Theta1 error: {np.abs(targets[2] - targets_a[2]):.2f}")
    # print(f"Theta2 error: {np.abs(targets[3] - targets_a[3]):.2f}")
