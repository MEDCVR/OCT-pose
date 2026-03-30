"""
Script for evaluating pose estimation models.
Calculates metrics (position, rotation, etc.) and saves results to JSON.
"""
import os
import json
import statistics
from time import time
from functools import partial
from typing import Dict, Any, Tuple

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from config import main_cfg as config
from config_utils import EulerEstimation, ModelZoo
from datasets.real_dataset import RealDataset
from train_utils.training_cfgs import training_cfg_list


def test_dense(model, dataloader, criterion, metrics_func):
    """Run evaluation for dense models (e.g., MultiViewMIP)."""
    print('TESTING Dense Model.....')
    model.eval()

    results = {
        'loss': [],
        'distance_error': [],
        'rx_error': [], 'ry_error': [], 'rz_error': [],
        'theta1_error': [], 'theta2_error': [],
        'volume_results': {}
    }

    num_samples = len(dataloader.dataset)
    print(f'Num samples: {num_samples}')

    start_time = time()
    
    with torch.no_grad():
        for data in tqdm(dataloader):
            inputs = data['input']
            targets = data['target'].to(config.device)
            metrics_dict = data["metrics_dict"]
            volume_path = data['vol_path'][0]
            
            # Forward pass
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            results['loss'].append(loss.item())

            # Calculate metrics
            if config.estimate_euler_angles == EulerEstimation.Off:
                d_err, t1_err, t2_err = metrics_func(outputs, metrics_dict, config)
                results['distance_error'].append(d_err)
                results['theta1_error'].append(t1_err)
                results['theta2_error'].append(t2_err)
                results['volume_results'][volume_path] = [d_err, t1_err, t2_err]
            else:
                d_err, rx, ry, rz, t1, t2 = metrics_func(outputs, metrics_dict, config)
                results['distance_error'].append(d_err)
                results['rx_error'].append(rx)
                results['ry_error'].append(ry)
                results['rz_error'].append(rz)
                results['theta1_error'].append(t1)
                results['theta2_error'].append(t2)
                
                # print(f"Sample results: {[d_err, rx, ry, rz, t1, t2]}")
                results['volume_results'][volume_path] = [d_err, rx, ry, rz, t1, t2]

    avg_time = (time() - start_time) / num_samples
    return results, avg_time


def test_voxelnext(model, dataloader, criterion, metrics_func):
    """Run evaluation for VoxelNeXt models."""
    print('TESTING VoxelNeXt Model.....')
    model.eval()

    results = {
        'loss': [],
        'distance_error': [],
        'rx_error': [], 'ry_error': [], 'rz_error': [],
        'theta1_error': [], 'theta2_error': [],
        'volume_results': {}
    }

    num_samples = len(dataloader.dataset)
    print(f'Num samples: {num_samples}')

    start_time = time()

    with torch.no_grad():
        for data in tqdm(dataloader):
            inputs = data['input']
            targets = data['target_keypoints'].to(config.device)
            metrics_dict = data["metrics_dict"]
            vol_shape = data['vol_shape']
            volume_path = data['vol_path'][0]

            # Ensure vol_shape is 2D [B, 3]
            if len(vol_shape.size()) == 1:
                vol_shape = vol_shape.unsqueeze(0)
                
            # Forward pass (VoxelNeXt specific signature)
            outputs, pred_hm, pred_reg, target_hm, target_reg = model(inputs, vol_shape, targets.unsqueeze(0))
            
            # Calculate loss
            loss, _, _ = criterion(pred_hm, pred_reg, target_hm, target_reg)
            results['loss'].append(loss.item())
            
            # Calculate metrics
            if config.estimate_euler_angles == EulerEstimation.Off:
                d_err, t1_err, t2_err = metrics_func(outputs, metrics_dict, config)
                results['distance_error'].append(d_err)
                results['theta1_error'].append(t1_err)
                results['theta2_error'].append(t2_err)
                results['volume_results'][volume_path] = [d_err, t1_err, t2_err]
            else:
                d_err, rx, ry, rz, t1, t2 = metrics_func(outputs, metrics_dict, config)
                results['distance_error'].append(d_err)
                results['rx_error'].append(rx)
                results['ry_error'].append(ry)
                results['rz_error'].append(rz)
                results['theta1_error'].append(t1)
                results['theta2_error'].append(t2)
                
                # print(f"Sample results: {[d_err, rx, ry, rz, t1, t2]}")
                results['volume_results'][volume_path] = [d_err, rx, ry, rz, t1, t2]

    avg_time = (time() - start_time) / num_samples
    return results, avg_time


def print_stats(results: Dict[str, Any]):
    """Print mean and std deviation for all metric lists in results."""
    for key, values in results.items():
        if key == "volume_results" or not values:
            continue
            
        print(f'---- {key} ----')
        print(f'Mean: {sum(values)/len(values):.4f}')
        if len(values) > 1:
            print(f'Std Dev: {statistics.stdev(values):.4f}')


def load_model(checkpoint_path: str, model_class, model_kwargs):
    """Load model weights, handling SoftArgmax buffer exclusion."""
    assert checkpoint_path is not None, "Please specify a path for model weights in config file"
    
    # Initialize model
    model = model_class(**model_kwargs)
    
    # Load state dict
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    state_dict = checkpoint['model_state_dict']

    # Remove SoftArgmax grid buffers (they depend on input size and must be regenerated)
    for k in ('backbone.softarg._xs', 'backbone.softarg._ys'):
        state_dict.pop(k, None)

    model.load_state_dict(state_dict, strict=False)
    model.to(config.device)
    model.eval()
    
    return model


if __name__ == '__main__':
    # 1. Setup Configuration
    model_cfg = training_cfg_list[config.model.value]
    transform_func = model_cfg['transform_func']
    metrics_func = model_cfg['metrics_func']
    collate_func = model_cfg['collate_func']

    # 2. Setup Dataset & Loader
    test_set = RealDataset(
        config.test_data_root, 
        config, 
        return_boxes=(config.estimate_euler_angles != EulerEstimation.Off)
    )
    test_set.transform = partial(transform_func, config=config, augmentations=None)
    
    test_loader = DataLoader(
        test_set, 
        batch_size=1, 
        shuffle=False, 
        num_workers=config.loader_num_workers, 
        collate_fn=collate_func
    )

    # 3. Load Model
    print(f"Loading model from: {config.load_checkpoint_test}")
    model = load_model(
        config.load_checkpoint_test, 
        model_cfg['model'], 
        model_cfg['kwargs']
    )

    # 4. Run Evaluation
    criterion = model_cfg['criterion']
    
    if config.model == ModelZoo.AdaptedVoxelNeXt:
        outputs, time_taken = test_voxelnext(model, test_loader, criterion, metrics_func)
    else:
        outputs, time_taken = test_dense(model, test_loader, criterion, metrics_func)

    # 5. Save Results
    checkpoint_name = os.path.splitext(os.path.basename(config.load_checkpoint_test))[0]
    save_filename = f"/mnt/pose_results/{checkpoint_name}.json"
    
    # Convert keys to string for JSON serialization
    json_results = {str(k): v for k, v in outputs['volume_results'].items()}
    
    with open(save_filename, 'w') as f:
        json.dump(json_results, f, indent=4)
    print(f'Volume results saved to: {save_filename}')
    
    # 6. Print Statistics
    print_stats(outputs)
    print(f'Average time per sample: {time_taken:.4f} seconds')
