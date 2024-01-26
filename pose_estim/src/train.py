import torch
import numpy as np 
import datasets as ds
from config import *
from torch.utils.data import DataLoader
from models import Zunair
import matplotlib.pyplot as plt
from tqdm import tqdm


def validate(model, dataloader, data, epoch, criterion):
    print('Validating')
    model.eval()
    valid_running_loss = 0.0
    counter = 0
    # calculate the number of batches
    num_batches = int(len(data)/dataloader.batch_size)
    with torch.no_grad():
        for i, data in tqdm(enumerate(dataloader), total=num_batches):
            counter += 1
            volume, angles = data['volume'].to(DEVICE), data['angles'].to(DEVICE)
            # flatten the keypoints
            outputs = model(volume)
            loss = criterion(outputs, angles)
            valid_running_loss += loss.item()
            # plot the predicted validation keypoints after every...
            # ... predefined number of epochs
            if (epoch+1) % 1 == 0 and i == 0:
                print('Estimated Angles:', outputs[0])
                print('Ground Truth Angles:', angles[0])
        
    valid_loss = valid_running_loss/counter
    return valid_loss


def fit(model, dataloader, data, criterion, optimizer):
    print('Training')
    model.train()
    train_running_loss = 0.0
    counter = 0
    # calculate the number of batches
    num_batches = int(len(data)/dataloader.batch_size)
    for i, data in tqdm(enumerate(dataloader), total=num_batches):
        with torch.autograd.set_detect_anomaly(True):
            counter += 1
            volume, angles = data['volume'].to(DEVICE), data['angles'].to(DEVICE)
            # flatten the keypoints
            optimizer.zero_grad()
            outputs = model(volume)
            loss = criterion(outputs, angles)
            train_running_loss += loss.item()
            loss.backward()
            optimizer.step()
            
    train_loss = train_running_loss/counter
    return train_loss


def train(train_config, model, train_loader, train_data, valid_loader, valid_data, savename):
  # optimizer
  optimizer = train_config['Optimizer']
  # Loss Function
  criterion = train_config['Criterion']

  train_loss = []
  valid_loss = []
  for epoch in range(EPOCHS):
    print(f"Epoch {epoch+1} of {EPOCHS}")
    train_epoch_loss = fit(model, train_loader, train_data, criterion, optimizer)
    train_loss.append(train_epoch_loss)
    valid_epoch_loss = validate(model, valid_loader, valid_data, epoch, criterion)
    valid_loss.append(valid_epoch_loss)

    print(f"Train Loss: {train_epoch_loss:.12f}")
    print(f"Valid Loss: {valid_epoch_loss:.12f}")
    
    torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'loss': criterion,
                }, SAVE_MODEL_PATH + savename + '_' + str(epoch) + '.pth')
  # loss plots
  plt.figure(figsize=(10, 7))
  plt.plot(train_loss, color='orange', label='train loss')
  plt.xlabel('Epochs')
  plt.ylabel('Loss')
  plt.legend()
  plt.savefig(f"{OUTPUT_PATH}/loss.png")
  plt.show()
  
  print('DONE TRAINING')


def main():
    # Path to labels
    data_dir = 'D:\\UofT\\code libs\\pose\\pose_estim\\TrainData\\2023-10-01\\joint_angles.csv'
    path = 'D:\\UofT\\code libs\\pose\\pose_estim\\TrainData\\'

    # Split samples into training and testing data
    train_samples, test_samples = ds.train_test_split(data_dir, TRAIN_SPLIT)

    # Create datasets and loaders
    train_data = ds.OCT_Dataset(train_samples, path)
    test_data = ds.OCT_Dataset(test_samples, path)
    train_loader = DataLoader(train_data, batch_size=BATCH_SIZE)
    valid_loader = DataLoader(test_data, batch_size=BATCH_SIZE)

    # Check data size
    sample = train_data[0]['volume']
    print(sample.shape())


    # Create the model
    model = Zunair()
    model.train()
    model.to(DEVICE)

    # Configure training
    train_config = {'Batch Size' : BATCH_SIZE,
                    'Learning Rate' : LR,
                    'Epochs' : EPOCHS,
                    'Optimizer' : torch.optim.Adam(params=model.parameters(), lr=LR),
                    'Criterion' : torch.nn.MSELoss()
                    }

if __name__ == '__main__':
    main()