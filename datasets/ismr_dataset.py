import os
from enum import Enum

from torch.utils.data import Dataset


class ISMRSampleType(Enum):
    Bot1 = "Bot1"
    Bot2 = "Bot2"
    Side1 = "Side1"
    Side2 = "Side2"
    Top1 = "Top1"
    Top2 = "Top2"


class ISMRDataset(Dataset):
    """
    A dataset class for the ISMR dataset
    Assumes the directory structure is as follows:
    :param root_dir:
    ├── Bot1
    │   ├── filename1
    │   ├── filename2
    │   ├── ...
    ├── Bot2
    │   ├── ...
    ├── Side1
    │   ├── ...
    ├── Side2
    │   ├── ...
    ├── Top1
    │   ├── ...
    └── Top2
        ├── ...
    The directory structure depends on the sample types (Bot1, Bot2, Side1 ...). The sample types are defined
    in the ISMRSampleType enum.
    Loads the data into a dictionary with keys as the sample types and values as lists of file paths.
    Users can access data by index, or by index and sample type.
    """

    def __init__(self, root_dir, filter_f=None, transform=None):
        self.root_dir = root_dir
        self.filter_f = filter_f
        self.transform = transform

        self.data = {
            sample_type: [] for sample_type in ISMRSampleType
        }

        self._load_data()

    def __len__(self):
        total_len = 0
        for key in self.data:
            total_len += len(self.data[key])
        return total_len

    def __getitem__(self, idx):
        """
        Given all file paths, return the file path at the given index
        """
        for key in self.data:
            if idx < len(self.data[key]):
                return self.get_item(key, idx), key
            else:
                idx -= len(self.data[key])
        raise IndexError("Index out of range")

    def get_item(self, type, idx):
        """
        Given file paths for a specific type (Bot1, Bot2, Side1 ... @see ISMRSampleType),
        return the file path at the given index
        """
        filepath = self.data[type][idx]
        if self.transform:
            return self.transform(filepath, type)
        return filepath

    def get_item_by_name(self, type, filename):
        """
        Given file paths for a specific type (Bot1, Bot2, Side1 ... @see ISMRSampleType),
        return the file path with the given filename
        """
        for filepath in self.data[type]:
            if filename in filepath:
                if self.transform:
                    return self.transform(filepath, type)
                return filepath
        return None

    def _load_data(self):
        for sub_dir in self.data:
            target_dir = os.path.join(self.root_dir, sub_dir.value)
            for filename in os.listdir(target_dir):
                if self.filter_f and not self.filter_f(filename):
                    continue
                filepath = os.path.join(target_dir, filename)
                self.data[sub_dir].append(filepath)


def transform_ismr_angles(file_path: str, sample_type: ISMRSampleType | str):
    theta1, theta2 = 0, 0

    type_str = sample_type if sample_type is str else sample_type.value

    angle = int(file_path.split('_')[-1].split('.')[0])
    if type_str == ISMRSampleType.Side1.value or type_str == ISMRSampleType.Side2.value:
        theta2 = angle
    else:
        theta1 = angle
    if type_str == ISMRSampleType.Bot1.value or type_str == ISMRSampleType.Top2.value:
        theta1 = 180 - theta1
    if type_str == ISMRSampleType.Bot2.value or type_str == ISMRSampleType.Top1.value:
        theta1 = -(180 + theta1)

    return file_path, theta1, theta2
