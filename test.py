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
from torch.utils.data import DataLoader
import json  # new import for saving JSON

def test_dense(model, dataloader, dataset, criterion, metrics_func):
    print('TESTING Dense Model.....')
    model.eval()

    test_losses = []
    distances = []
    rx = []
    ry = []
    rz = []
    wrist_angles = []
    finger_angles = []

    num_samples = len(dataset)
    print('num_samples:', num_samples)

    # Initialize new dictionary for results per volume
    volume_results = {}

    with torch.no_grad():
        start = time()
        num_batches = int(len(dataset)/dataloader.batch_size)
        with torch.no_grad():
            for i, data in tqdm(enumerate(dataloader), total=num_batches):
                
                input, target, metrics_dict = data['input'], data['target'].to("cuda"), \
                                                data["metrics_dict"]
                volume_path = data['vol_path'][0]
                print("Volume path:", volume_path)
                    
                #print('Input:', input)
                outputs = model(input)

                loss = criterion(outputs, target)
                test_losses.append(loss.detach().item())
        
                if config.estimate_euler_angles == EulerEstimation.Off:
                    d_err, theta1_err, theta2_err = metrics_func(outputs, metrics_dict, config)
                    distances.append(d_err)
                    wrist_angles.append(theta1_err)
                    finger_angles.append(theta2_err)
                    
                    # Save the current sample results for the volume using volume_key
                    volume_results[volume_path] = [d_err, theta1_err, theta2_err]
                else:
                    d_err, rx_err, ry_err, rz_err, theta1_err, theta2_err = metrics_func(outputs, metrics_dict, config)
                    distances.append(d_err)
                    rx.append(rx_err)
                    ry.append(ry_err)
                    rz.append(rz_err)
                    wrist_angles.append(theta1_err)
                    finger_angles.append(theta2_err)
                    
                    # Save the current sample results for the volume using volume_key
                    print([d_err, rx_err, ry_err, rz_err, theta1_err, theta2_err])
                    volume_results[volume_path] = [d_err, rx_err, ry_err, rz_err, theta1_err, theta2_err]

        stop = time()
    average_time = (stop - start)/num_samples    

    if config.estimate_euler_angles == EulerEstimation.Off:
        return {'loss': test_losses, 'distance error': distances, 'theta1 error': wrist_angles, ' theta2 error': finger_angles, 'volume results': volume_results}, average_time
    else:
        return {'loss': test_losses, 'distance error': distances, 'rx error': rx, 
                'ry error': ry, 'rz error': rz, 'theta1 error': wrist_angles, 'theta2 error': finger_angles, 'volume results': volume_results}, average_time
    

def test_voxelnext(model, dataloader, dataset, criterion, metrics_func):
    print('TESTING.....')
    model.eval()

    test_losses = []
    distances = []
    rx = []
    ry = []
    rz = []
    wrist_angles = []
    finger_angles = []

    num_samples = len(dataset)
    print('num_samples:', num_samples)

    # Initialize new dictionary for results per volume
    volume_results = {}

    with torch.no_grad():
        start = time()
        num_batches = int(len(dataset)/dataloader.batch_size)
        with torch.no_grad():
            for i, data in tqdm(enumerate(dataloader), total=num_batches):
            
                input, target, metrics_dict, vol_shape = data['input'], data['target_keypoints'].to("cuda"), \
                                                data["metrics_dict"], data['vol_shape']

                volume_path = data['vol_path'][0]
                print("Volume path:", volume_path)

                #print('input shape:', input.shape)
                # Ensure vol_shape is 2D by unsqueezing if necessary
                if len(vol_shape.size()) == 1:  # Check if vol_shape is 1D
                    vol_shape = vol_shape.unsqueeze(0)  # Add a batch dimension
                    
                #print('Input:', input)
                # outputs = model(input)
                outputs, pred_hm, pred_reg, target_hm, target_reg = model(input, vol_shape, target.unsqueeze(0))

                loss, hm_loss, reg_loss = criterion(pred_hm, pred_reg, target_hm, target_reg)
                test_losses.append(loss.detach().item())
                                
                if config.estimate_euler_angles == EulerEstimation.Off:
                    d_err, theta1_err, theta2_err = metrics_func(outputs, metrics_dict, config)
                    distances.append(d_err)
                    wrist_angles.append(theta1_err)
                    finger_angles.append(theta2_err)
                    
                    # Save the current sample results for the volume using volume_key
                    volume_results[volume_path] = [d_err, theta1_err, theta2_err]
                else:
                    d_err, rx_err, ry_err, rz_err, theta1_err, theta2_err = metrics_func(outputs, metrics_dict, config)
                    distances.append(d_err)
                    rx.append(rx_err)
                    ry.append(ry_err)
                    rz.append(rz_err)
                    wrist_angles.append(theta1_err)
                    finger_angles.append(theta2_err)
                    
                    # Save the current sample results for the volume using volume_key
                    print([d_err, rx_err, ry_err, rz_err, theta1_err, theta2_err])
                    volume_results[volume_path] = [d_err, rx_err, ry_err, rz_err, theta1_err, theta2_err]

        stop = time()
    average_time = (stop - start)/num_samples    

    if config.estimate_euler_angles == EulerEstimation.Off:
        return {'loss': test_losses, 'distance error': distances, 'theta1 error': wrist_angles, ' theta2 error': finger_angles, 'volume results': volume_results}, average_time
    else:
        return {'loss': test_losses, 'distance error': distances, 'rx error': rx, 
                'ry error': ry, 'rz error': rz, 'theta1 error': wrist_angles, 'theta2 error': finger_angles, 'volume results': volume_results}, average_time
    

def test(model, dataloader, dataset, criterion, metrics_func):
    print('TESTING VOXELNEXT.....')
    model.eval()

    test_losses = []
    distances = []
    rx = []
    ry = []
    rz = []
    wrist_angles = []
    finger_angles = []

    num_samples = len(dataset)
    print('num_samples:', num_samples)

    with torch.no_grad():
        start = time()
        num_batches = int(len(dataset)/dataloader.batch_size)
        with torch.no_grad():
            for i, data in tqdm(enumerate(dataloader), total=num_batches):
            
                input, target, metrics_dict = data['input'], data['target'].to(config.device), data["metrics_dict"]
                
                outputs = model(input)

                loss = criterion(outputs, target)
                test_losses.append(loss.detach().item())
                
                if config.estimate_euler_angles == EulerEstimation.Off:
                    d_err, theta1_err, theta2_err = metrics_func(outputs, metrics_dict, config)
                    distances.append(d_err)
                    wrist_angles.append(theta1_err)
                    finger_angles.append(theta2_err)
                else:
                    d_err, rx_err, ry_err, rz_err, theta1_err, theta2_err = metrics_func(outputs, metrics_dict, config)
                    distances.append(d_err)
                    rx.append(rx_err)
                    ry.append(ry_err)
                    rz.append(rz_err)
                    wrist_angles.append(theta1_err)
                    finger_angles.append(theta2_err)

        stop = time()
    average_time = (stop - start)/num_samples    

    if config.estimate_euler_angles == EulerEstimation.Off:
        return {'loss': test_losses, 'distance error': distances, 'theta1 error': wrist_angles, ' theta2 error': finger_angles}, average_time
    else:
        return {'loss': test_losses, 'distance error': distances, 'rx error': rx, 
                'ry error': ry, 'rz error': rz, 'theta1 error': wrist_angles, 'theta2 error': finger_angles}, average_time

def get_var_name(var):
    for name, value in locals().items():
        if value is var:
            return name

def show_average_and_stdev(outputs):

    #print(outputs["volume results"])
    for key in outputs.keys():
        if key == "volume results":
            continue
        var = outputs[key]
        name = key
        print('----', name, '----')
        print('Mean:', sum(var)/len(var))
        print('Standard deviation:', statistics.stdev(var))



if __name__ == '__main__':

    #torch.manual_seed(0)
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
    
    test_set = RealDataset(config.test_data_root, config, return_boxes=config.estimate_euler_angles)

    test_set.transform = partial(transform_func, config=config, augmentations=None)

    test_loader = DataLoader(test_set, batch_size=1, shuffle=False, num_workers=config.loader_num_workers, collate_fn=model_cfg['collate_func'])
    assert config.load_checkpoint_test is not None, "Please specify a path for model weights in config file"
    saved_model = torch.load(config.load_checkpoint_test, map_location="cpu")
    saved_model = saved_model['model_state_dict']

    for k in ('backbone.softarg._xs', 'backbone.softarg._ys'):
        saved_model.pop(k, None)                 # delete if present

    model.load_state_dict(saved_model, strict=False)


    #model.load_state_dict(saved_model['model_state_dict'])
    model.eval()
    model.to(config.device)

    #outputs, time_taken = test_voxelnext(model, test_loader, test_set, criterion, metrics_func)
    outputs, time_taken = test_dense(model, test_loader, test_set, criterion, metrics_func)

    save_filename = "/mnt/pose_results/MultiViewMIP_k=3_epoch=185.json"
    # Save the volume_results dictionary to a JSON file, convert keys to string
    with open(save_filename, 'w') as f:
        json.dump({str(k): v for k, v in outputs['volume results'].items()}, f)
    print('Volume results saved json')
    
    show_average_and_stdev(outputs)
    print('Average time taken per sample:', time_taken, 'seconds')

        
