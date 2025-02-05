from torch.utils.data import Subset
import torch

def uniform_split(dataset, validation_size, corrupt_indices=None):
    if validation_size == 0:
        empty_dataset = Subset(dataset, [])
        if corrupt_indices:
            return Subset(dataset, [idx for idx in range(len(dataset)) if idx not in corrupt_indices]), empty_dataset
        return dataset, empty_dataset

    train_indices = []
    val_indices = []

    total_size = len(dataset)
    val_size = int(total_size * validation_size)
    val_every_nth = total_size // val_size

    for idx in range(len(dataset)):
        if corrupt_indices and idx in corrupt_indices:
            continue  # Skip corrupt indices
        if idx % val_every_nth == 0:
            val_indices.append(idx)
        else:
            train_indices.append(idx)

    train_dataset = Subset(dataset, train_indices)
    val_dataset = Subset(dataset, val_indices)

    return train_dataset, val_dataset


def load_backbone_weights(model, model_path):
    '''Loads the pretrained weights for the feature extractor only.
        Used for MedNet3D and MedNet3D Modified. Note that the saved models
        provided by the MedNet authors only provide weights for the backbone, 
        and not any deconv layers, making it easy to loop through these. 
    '''
    saved_model = torch.load(model_path)
    
    saved_state_dict = saved_model['state_dict']

    for save_key in saved_state_dict:
        
        key = save_key.replace('module.', '') 
        model.state_dict()[key].copy_(saved_state_dict[save_key])

    return model

def load_backbone_weights2(model, model_path):
    '''Loads the pretrained weights for the feature extractor only.
        Used for MedNet3D and MedNet3D Modified. Note that the saved models
        provided by the MedNet authors only provide weights for the backbone, 
        and not any deconv layers, making it easy to loop through these. 
    '''
    saved_model = torch.load(model_path)
    
    saved_state_dict = saved_model['model_state_dict']

    for save_key in saved_state_dict:
        
        key = save_key.replace('module.', '') 
        if 'head.reg_head' not in key:
            model.state_dict()[key].copy_(saved_state_dict[save_key])

    return model