import torch
from config import main_cfg as config
#import MinkowskiEngine as ME
import spconv.pytorch as spconv


def mink_collate_fn(batch):
    """
    Custom collate function for PyTorch DataLoader.

    Args:
        batch (list of dict): A batch of items where each item is a dictionary.

    Returns:
        dict: A batch dictionary where one key has custom collation, and others use default collation.
    """
    # Initialize the batch dictionary
    batch_dict = {}

    # Loop through all keys in the dictionary
    for key in batch[0]:
        if key == "input":
            # Custom collation logic for 'custom_key'
            # Example: If "custom_key" values are tensors, concatenate along the first dimension
            cntr=0
            for item in batch:
                num_points = item[key].F.shape[0]
                batch_idx = torch.ones((num_points, 1)).to(config.device) * int(cntr)
                if cntr == 0:
                    coords = torch.cat((batch_idx, item[key].C), dim=1).type(torch.int32)
                    features = item[key].F
                else:
                    coords_i = torch.cat((batch_idx, item[key].C), dim=1).type(torch.int32)
                    coords = torch.cat((coords, coords_i), dim=0)
                    features = torch.cat((features, item[key].F), dim=0).type(torch.float32)

                cntr += 1
            batch_dict[key] = ME.SparseTensor(coordinates=coords, features=features, device=config.device)
        else:
            # Default collation for all other keys
            batch_dict[key] = torch.utils.data.default_collate([item[key] for item in batch])

    return batch_dict

def spconv_collate_fn(batch):
    """
    Custom collate function for PyTorch DataLoader.

    Args:
        batch (list of dict): A batch of items where each item is a dictionary.

    Returns:
        dict: A batch dictionary where one key has custom collation, and others use default collation.
    """
    # Initialize the batch dictionary
    batch_dict = {}
    volume_size = batch[0]['vol_shape']
    batch_size = len(batch)
    # Loop through all keys in the dictionary
    for key in batch[0]:
        if key == "input":
            # Custom collation logic for 'custom_key'
            # Example: If "custom_key" values are tensors, concatenate along the first dimension
            cntr=0
            for item in batch:
                num_points = item[key].features.shape[0]
                batch_idx = torch.ones((num_points, 1)).to(config.device) * int(cntr)
                if cntr == 0:
                    coords = item[key].indices
                    coords[:, 0] = batch_idx.squeeze()
                    features = item[key].features
                else:
                    coords_i = item[key].indices
                    coords_i[:, 0] = batch_idx.squeeze()
                    coords = torch.cat((coords, coords_i), dim=0)
                    features = torch.cat((features, item[key].features), dim=0).type(torch.float32)

                cntr += 1
            batch_dict[key] = spconv.SparseConvTensor(features, coords, volume_size, batch_size=batch_size)
        else:
            # Default collation for all other keys
            batch_dict[key] = torch.utils.data.default_collate([item[key] for item in batch])

    return batch_dict

