import torch
import torch.optim as optim
from tqdm import tqdm
import numpy as np

def train_epoch(model, criterion, optimizer, train_loader, device=torch.device('cuda'), dtype=torch.float, logger=None):
    model.train()

    for batch_idx, (inputs, targets, extras) in tqdm(
            enumerate(train_loader), total=len(train_loader), desc="Batches", leave=False):
        inputs, targets = inputs.to(device, dtype), targets.to(device, dtype)
        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, targets)
        loss.backward()
        optimizer.step()

        if logger:
            logger(outputs, targets, extras, loss.item())
    #if logger:
        ## Eriks print statements (remove later)
        #print('Train Loss:', np.mean(logger.losses))


def val_epoch(model, criterion, val_loader, device=torch.device('cuda'), dtype=torch.float, logger=None):
    model.eval()

    with torch.no_grad():
        for batch_idx, (inputs, targets, extras) in tqdm(
                enumerate(val_loader), total=len(val_loader), desc="Batches", leave=False):
            inputs, targets = inputs.to(device, dtype), targets.to(device, dtype)
            outputs = model(inputs)
            loss = criterion(outputs, targets)

            if logger:
                logger(outputs, targets, extras, loss.item())
        #if logger:
            #print('Valid Loss:', np.mean(logger.losses))
            #print('Keypoints pos. error:', np.mean(logger.position_errors))
            #print('Keypoints theta1 error:', np.mean(logger.theta1_errors))
            #print('Keypoints theta2 error:', np.mean(logger.theta2_errors))


def test_epoch(model, test_loader, result_collector, device=torch.device('cuda'), dtype=torch.float):
    model.eval()

    with torch.no_grad():
        for batch_idx, (inputs, targets, extra) in tqdm(
                enumerate(test_loader), total=len(test_loader), desc="Batches", leave=False):
            outputs = model(inputs.to(device, dtype))
            result_collector(outputs, targets, extra)
