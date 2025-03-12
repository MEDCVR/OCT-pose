import json
import os
import pickle
import numpy as np
from torch.utils.data import Dataset
import tqdm
from datasets.util import pc_normalize, farthest_point_sample
#from utils.napari_visualization_test import visualize_in_napari


class RealDataset(Dataset):
    def __init__(self, data_root, config, transform=None, return_boxes=False):
        self.data_root = data_root

        self.transform = transform
        self.return_boxes = return_boxes
        self.config = config

        self.data = []
        self._load_data()

    def __getitem__(self, idx):
        volume_path = self.data[idx]
        return self.get_item(volume_path)

    def get_item(self, volume_path):

        metadata_path = volume_path.replace("data-mip", "labels_all") \
                                    .replace("data", "labels_all") \
                                    .replace("_artprev", "") \
                                    .replace("_preview", "")
        # metadata_path = re.sub(r'aug_\d+_', '', metadata_path)
        metadata_path = metadata_path.replace(".npy", ".json")

        volume = np.load(volume_path, allow_pickle=True)

        if len(volume.shape) > 3:
            volume = volume.squeeze()

        if self.config.slices28:
            volume = volume[:, ::self.config.downsample_factor[2], ::self.config.downsample_factor[1]]
        else:
            volume = volume[::self.config.downsample_factor[0], ::self.config.downsample_factor[2], ::self.config.downsample_factor[1]]
        
        #volume = np.transpose(volume, (2, 0, 1))  # height, depth, width -> width, height, depth
        # volume = np.transpose(volume[0], (0, 2, 1))  # for full-size volumes
        volume = np.transpose(volume, (0, 2, 1))
        volume = np.flip(volume, axis=1)

        volume = volume / 255
        with open(metadata_path, "r") as f:
            data_json = json.load(f)
            if self.return_boxes:
                labels = {"bbox0" : data_json["bbox0"],
                            "bbox1" : data_json["bbox1"],
                            "bbox2" : data_json["bbox2"],
                            "vol_shape_label" : data_json["volume_size"],
                            "keypoints" : np.array(data_json["keypoints"])
                            }
            else:
                keypoints = np.array(data_json["keypoints"])
                labels = keypoints / data_json["volume_size"] * volume.shape

        # Below is the conversion from volume to voxelized point-cloud and from volume to voxelized depth-map
        # from utils.preprocessing import adjust_black_white_levels, signal_loss_depthwise
        # volume = adjust_black_white_levels(volume * 255.0, 130, 160) / 255.0  # Volume to Point-Cloud
        # volume[:, -10:, :] = 0  # Remove the noise at the top of volume
        # Zero-out all voxels below the first bright voxel along the height axis
        # volume = signal_loss_depthwise(volume, threshold=0.0, base_attenuation_rate=0.0, depth_attenuation_factor=100)

        if self.transform:
            return self.transform(volume, labels, volume_path)
        return volume, labels

    def __len__(self):
        return len(self.data)

    def get_input_size(self):
        volume_shape = self.__getitem__(0)[0].shape
        return volume_shape[-3:]

    def _load_data(self):
        for root, dirs, files in os.walk(self.data_root):
            for file in files:
                if file.endswith('.npy'):
                    self.data.append(os.path.join(root, file))


def load_bbox_from_json(json, num_boxes):
    """Converts bbox data in json to numpy"""
    boxes = np.zeros((num_boxes, 9))
    for i in range(num_boxes):
        boxname = 'bbox' + str(i)
        b = json[boxname]
        boxes[i, :] = b['x'], b['y'], b['z'], b['w'], b['h'], b['d'], b['rx'], b['ry'], b['rz']
    return boxes


def load_bbox_from_txt(txt_path):
    """Converts bbox data from txt to numpy array"""
    # Extract bounding boxes
    with open(txt_path, "r") as f:
        data = []
        for line in f:
            parts = line.split()
            # Convert the first 7 parts to floats and exclude the label (last part)
            numbers = list(map(float, parts[:7]))
            numbers.append(int(parts[7][-1]))
            data.append(numbers)

        # Convert the list of lists into a 2D numpy array
        return np.array(data)

def load_bbox_from_csv(csv_path):
    '''Loads labels from csv file'''
    data = np.genfromtxt(csv_path, delimiter=',')

    return data

class RealDatasetBbox(Dataset):
    """ Erik's implementation of the real dataset, since there might be some stuff I need to change
        to suit the point cloud models. 
    """

    def __init__(self, data_root, labels_dir=None, num_boxes=3, transform=None):
        self.data_root = data_root
        self.labels_dir = labels_dir
        self.transform = transform
        self.num_boxes = num_boxes
        self.class_names = ['box0', 'box1', 'box2']

        self.data = []
        self._load_data()

    def __getitem__(self, idx):
        volume_path = self.data[idx]
        return self.get_item(volume_path)

    def get_item(self, volume_path):
        if self.labels_dir is not None:
            volume_dir = os.path.dirname(volume_path)
            volume_name = os.path.basename(volume_path)
            subset_name = volume_dir.replace(self.data_root + '/', '')
            subset_name = subset_name.replace('_downsample', '')
            metadata_path = os.path.join(self.data_root, self.labels_dir, subset_name, volume_name.replace(".npy", ".json"))
        else:
            metadata_path = volume_path.replace(".npy", ".json")

        volume = np.load(volume_path) / 255.0
        volume = np.transpose(volume, (2, 0, 1))  # height, depth, width -> width, height, depth
        # volume = np.transpose(volume[0], (0, 2, 1))  # for full-size volumes
        volume = np.flip(volume, axis=1)

        with open(metadata_path, "r") as f:
            data_json = json.load(f)
            bboxes = load_bbox_from_json(data_json, self.num_boxes)
            #keypoints = keypoints / data_json["volume_size"] * volume.shape

        if self.transform:
            return self.transform(volume, bboxes)
        return volume, bboxes

    def __len__(self):
        return len(self.data)

    def get_input_size(self):
        volume_shape = self.__getitem__(0)['voxels'].shape
        return volume_shape[-3:]
    def _load_data(self):
        for root, dirs, files in os.walk(self.data_root):
            for file in files:
                if file.endswith('.npy'):
                    self.data.append(os.path.join(root, file))

class ModelNetDataLoader(Dataset):
    '''Dataset for PointNet++ based models'''
    def __init__(self, root, args, split='train', process_data=False):
        self.root = root
        self.npoints = args.num_point
        self.process_data = process_data
        self.uniform = args.use_uniform_sample
        self.use_normals = args.use_normals
        self.num_category = args.num_category

        if self.num_category == 10:
            self.catfile = os.path.join(self.root, 'modelnet10_shape_names.txt')
        else:
            self.catfile = os.path.join(self.root, 'modelnet40_shape_names.txt')

        self.cat = [line.rstrip() for line in open(self.catfile)]
        self.classes = dict(zip(self.cat, range(len(self.cat))))

        shape_ids = {}
        if self.num_category == 10:
            shape_ids['train'] = [line.rstrip() for line in open(os.path.join(self.root, 'modelnet10_train.txt'))]
            shape_ids['test'] = [line.rstrip() for line in open(os.path.join(self.root, 'modelnet10_test.txt'))]
        else:
            shape_ids['train'] = [line.rstrip() for line in open(os.path.join(self.root, 'modelnet40_train.txt'))]
            shape_ids['test'] = [line.rstrip() for line in open(os.path.join(self.root, 'modelnet40_test.txt'))]

        assert (split == 'train' or split == 'test')
        shape_names = ['_'.join(x.split('_')[0:-1]) for x in shape_ids[split]]
        self.datapath = [(shape_names[i], os.path.join(self.root, shape_names[i], shape_ids[split][i]) + '.txt') for i
                         in range(len(shape_ids[split]))]
        print('The size of %s data is %d' % (split, len(self.datapath)))

        if self.uniform:
            self.save_path = os.path.join(root, 'modelnet%d_%s_%dpts_fps.dat' % (self.num_category, split, self.npoints))
        else:
            self.save_path = os.path.join(root, 'modelnet%d_%s_%dpts.dat' % (self.num_category, split, self.npoints))

        if self.process_data:
            if not os.path.exists(self.save_path):
                print('Processing data %s (only running in the first time)...' % self.save_path)
                self.list_of_points = [None] * len(self.datapath)
                self.list_of_labels = [None] * len(self.datapath)

                for index in tqdm(range(len(self.datapath)), total=len(self.datapath)):
                    fn = self.datapath[index]
                    cls = self.classes[self.datapath[index][0]]
                    cls = np.array([cls]).astype(np.int32)
                    point_set = np.loadtxt(fn[1], delimiter=',').astype(np.float32)

                    if self.uniform:
                        point_set = farthest_point_sample(point_set, self.npoints)
                    else:
                        point_set = point_set[0:self.npoints, :]

                    self.list_of_points[index] = point_set
                    self.list_of_labels[index] = cls

                with open(self.save_path, 'wb') as f:
                    pickle.dump([self.list_of_points, self.list_of_labels], f)
            else:
                print('Load processed data from %s...' % self.save_path)
                with open(self.save_path, 'rb') as f:
                    self.list_of_points, self.list_of_labels = pickle.load(f)

    def __len__(self):
        return len(self.datapath)

    def _get_item(self, index):
        if self.process_data:
            point_set, label = self.list_of_points[index], self.list_of_labels[index]
        else:
            fn = self.datapath[index]
            cls = self.classes[self.datapath[index][0]]
            label = np.array([cls]).astype(np.int32)
            point_set = np.loadtxt(fn[1], delimiter=',').astype(np.float32)

            if self.uniform:
                point_set = farthest_point_sample(point_set, self.npoints)
            else:
                point_set = point_set[0:self.npoints, :]
                
        point_set[:, 0:3] = pc_normalize(point_set[:, 0:3])
        if not self.use_normals:
            point_set = point_set[:, 0:3]

        return point_set, label[0]

    def __getitem__(self, index):
        return self._get_item(index)
    


class PointCloudDataset(Dataset):
    """ Erik's implementation of the real dataset, since there might be some stuff I need to change
        to suit the point cloud models. 
    """

    def __init__(self, vol_dir, labels_dir=None, label_ext='.txt', num_boxes=3, transform=None):
        self.vol_dir = vol_dir
        self.labels_dir = labels_dir
        self.transform = transform
        self.num_boxes = num_boxes
        
        if label_ext == '.txt':
            self.label_proc = load_bbox_from_txt
        elif label_ext == '.csv':
            self.label_proc = load_bbox_from_csv
        else:
            raise ValueError('Invalid label extension, use .txt or .csv')
        self.label_ext = label_ext
        self.class_names = ['box0', 'box1', 'box2']

        self.data = []
        self._load_data()

    def __getitem__(self, idx):
        volume_path = self.data[idx]
        return self.get_item(volume_path)

    def get_item(self, volume_path):
        if self.labels_dir is not None:
            #volume_dir = os.path.dirname(volume_path)
            volume_name = os.path.basename(volume_path)
            #subset_name = volume_dir.replace(self.data_root + '/', '')
            #subset_name = subset_name.replace('_downsample', '')
            metadata_path = os.path.join(self.labels_dir, volume_name.replace(".npy", self.label_ext))
        else:
            metadata_path = volume_path.replace(".npy", self.label_ext)

        volume = np.load(volume_path) # Volume (pcloud in this case) is already in the right format

        
            #data = json.load(f)
        bboxes = self.label_proc(metadata_path)
            #keypoints = keypoints / data_json["volume_size"] * volume.shape

        if self.transform:
            return self.transform(volume, bboxes)
        return volume, bboxes

    def __len__(self):
        return len(self.data)

    def get_input_size(self):
        volume_shape = self.__getitem__(0)['voxels'].shape
        return volume_shape[-3:]

    def _load_data(self):
        for root, dirs, files in os.walk(self.vol_dir):
            for file in files:
                if file.endswith('.npy'):
                    self.data.append(os.path.join(root, file))


class ModelNetDataLoader(Dataset):
    def __init__(self, root, args, split='train', process_data=False):
        self.root = root
        self.npoints = args.num_point
        self.process_data = process_data
        self.uniform = args.use_uniform_sample
        self.use_normals = args.use_normals
        self.num_category = args.num_category

        if self.num_category == 10:
            self.catfile = os.path.join(self.root, 'modelnet10_shape_names.txt')
        else:
            self.catfile = os.path.join(self.root, 'modelnet40_shape_names.txt')

        self.cat = [line.rstrip() for line in open(self.catfile)]
        self.classes = dict(zip(self.cat, range(len(self.cat))))

        shape_ids = {}
        if self.num_category == 10:
            shape_ids['train'] = [line.rstrip() for line in open(os.path.join(self.root, 'modelnet10_train.txt'))]
            shape_ids['test'] = [line.rstrip() for line in open(os.path.join(self.root, 'modelnet10_test.txt'))]
        else:
            shape_ids['train'] = [line.rstrip() for line in open(os.path.join(self.root, 'modelnet40_train.txt'))]
            shape_ids['test'] = [line.rstrip() for line in open(os.path.join(self.root, 'modelnet40_test.txt'))]

        assert (split == 'train' or split == 'test')
        shape_names = ['_'.join(x.split('_')[0:-1]) for x in shape_ids[split]]
        self.datapath = [(shape_names[i], os.path.join(self.root, shape_names[i], shape_ids[split][i]) + '.txt') for i
                         in range(len(shape_ids[split]))]
        print('The size of %s data is %d' % (split, len(self.datapath)))

        if self.uniform:
            self.save_path = os.path.join(root, 'modelnet%d_%s_%dpts_fps.dat' % (self.num_category, split, self.npoints))
        else:
            self.save_path = os.path.join(root, 'modelnet%d_%s_%dpts.dat' % (self.num_category, split, self.npoints))

        if self.process_data:
            if not os.path.exists(self.save_path):
                print('Processing data %s (only running in the first time)...' % self.save_path)
                self.list_of_points = [None] * len(self.datapath)
                self.list_of_labels = [None] * len(self.datapath)

                for index in tqdm(range(len(self.datapath)), total=len(self.datapath)):
                    fn = self.datapath[index]
                    cls = self.classes[self.datapath[index][0]]
                    cls = np.array([cls]).astype(np.int32)
                    point_set = np.loadtxt(fn[1], delimiter=',').astype(np.float32)

                    if self.uniform:
                        point_set = farthest_point_sample(point_set, self.npoints)
                    else:
                        point_set = point_set[0:self.npoints, :]

                    self.list_of_points[index] = point_set
                    self.list_of_labels[index] = cls

                with open(self.save_path, 'wb') as f:
                    pickle.dump([self.list_of_points, self.list_of_labels], f)
            else:
                print('Load processed data from %s...' % self.save_path)
                with open(self.save_path, 'rb') as f:
                    self.list_of_points, self.list_of_labels = pickle.load(f)

    def __len__(self):
        return len(self.datapath)

    def _get_item(self, index):
        if self.process_data:
            point_set, label = self.list_of_points[index], self.list_of_labels[index]
        else:
            fn = self.datapath[index]
            cls = self.classes[self.datapath[index][0]]
            label = np.array([cls]).astype(np.int32)
            point_set = np.loadtxt(fn[1], delimiter=',').astype(np.float32)

            if self.uniform:
                point_set = farthest_point_sample(point_set, self.npoints)
            else:
                point_set = point_set[0:self.npoints, :]

        point_set[:, 0:3] = pc_normalize(point_set[:, 0:3])
        if not self.use_normals:
            point_set = point_set[:, 0:3]

        return point_set, label[0]

    def __getitem__(self, index):
        return self._get_item(index)

if __name__ == '__main__':
    from utils.preprocessing import adjust_black_white_levels
    from utils.vis_util import visualize_volume

    dataset = RealDataset(data_root='E:\\pose-estimation\\samples\\aug_train_data', 
                          labels_dir='E:\\pose-estimation\\samples\\aug_train_labels')

    volume, keypoints = dataset[909]
    print(volume.shape, keypoints.shape, "\n volume max, min:", volume.max(), volume.min())

    #volume = adjust_black_white_levels(volume * 255.0, 130, 160) # / 255.0
    visualize_in_napari(volume_data=volume * 255, keypoints=keypoints, scale_factors=(15.876 * 40, 9.375, 13.481), sphere_radius=200)
    # visualize_volume(volume, keypoints, adjust_black_white=False)
