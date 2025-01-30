from datasets.real_dataset import RealDataset
from functools import partial
from train_utils.training_cfgs import training_cfg_list
from config import main_cfg as config
from config_utils import EulerEstimation
from datasets.stl_keypoints_dataset_v3 import STLKeypointsDatasetMinimal
import torch
from tqdm import tqdm
import statistics
from time import time

def test(model, dataset, criterion, metrics_func):
    print('Validating')
    model.eval()

    test_losses = []
    distances = []
    rx = []
    ry = []
    rz = []
    wrist_angles = []
    finger_angles = []

    num_samples = len(dataset)
    with torch.no_grad():
        start = time()
        for i in range(num_samples):
            data = dataset[i]
        
            input, target, metrics_dict = data['input'].to(config.device), data['target'].to(config.device), data["metrics_dict"]

            outputs = model(input)
            
            loss = criterion(outputs, target)
            distances.append(loss.detach().item())
            
            if config.estimate_euler_angles == EulerEstimation.Off:
                d_err, theta1_err, theta2_err = metrics_func(outputs, metrics_dict, config)
                distances += d_err
                wrist_angles += theta1_err
                finger_angles += theta2_err
            else:
                d_err, rx_err, ry_err, rz_err, theta1_err, theta2_err = metrics_func(outputs, metrics_dict, config)
                distances += d_err
                rx += rx_err
                ry += ry_err
                rz += rz_err
                wrist_angles += theta1_err
                finger_angles += theta2_err

        stop = time()
    average_time = (stop - start)/num_samples    

    if config.estimate_euler_angles == EulerEstimation.Off:
        return (test_losses, distances, wrist_angles, finger_angles), average_time
    else:
        return (test_losses, distances, rx, ry, rz, wrist_angles, finger_angles), time_taken

def get_var_name(var):
    for name, value in locals().items():
        if value is var:
            return name

def show_average_and_stdev(outputs):

    for i in range(len(outputs)):
        var = outputs[i]
        name = get_var_name(var)
        print('----', name, '----')
        print('Mean:', sum(var)/len(var))
        print('Standard deviation:', statistics.stdev(var))



if __name__ == '__main__':


    ####### ----- Load approprate model, transform function and metrics function ---- ####
    model_cfg = training_cfg_list[config.model.value]
    transform_func = model_cfg['transform_func']
    metrics_func = model_cfg['metrics_func']
    model = model_cfg['model'](**model_cfg['kwargs'])
    model_name = model_cfg['savename']
    criterion = model_cfg['criterion']

    ##### ------- Create testing dataset ------ ##########
    if config.estimate_euler_angles == EulerEstimation.Off:
        return_boxes = False
    if config.is_data_real:
        test_set = RealDataset(config.data_root, config.label_root, return_boxes=return_boxes)
    else:
        test_set = STLKeypointsDatasetMinimal(config.data_root)

    test_set.dataset.transform = partial(transform_func, config=config, augmentations=None)

    assert config.load_checkpoint_test is not None, "Please specify a path for model weights in config file"
    saved_model = torch.load(config.load_checkpoint_test)
    model.load_state_dict(saved_model['model_state_dict'])
    model.eval()
    model.to(config.device)

    outputs, time_taken = test(model, test_set, criterion)

    show_average_and_stdev(outputs)
    print('Average time taken per sample:', time_taken, 'seconds')
