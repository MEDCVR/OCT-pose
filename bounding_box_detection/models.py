import torch
import torch.nn as nn
import timm

class Pseudo3DResNet(nn.Module):

    def __init__(self, depth_dim, num_boxes):
        super().__init__()
        num_points = num_boxes * 8 * 3

        # Create transition layers
        transition_layers = []
        if depth_dim % 2 == 0:
            num_transition_layers = int(depth_dim/2 - 2)
            for i in range(num_transition_layers):
                transition_layers.append(self.__transition_block())
            transition_layers.append(self.__final_block())
        else:
            num_transition_layers = int(depth_dim/2 - 1)
            for i in range(num_transition_layers):
                transition_layers.append(self.__transition_block())
        self.transition = nn.Sequential(*transition_layers)

        # Load pre-trained model from timm
        self.resnet = timm.create_model('resnet50', pretrained=True)

        # Modify the model head for fine-tuning
        num_features = self.resnet.fc.in_features
        self.resnet.fc = nn.Linear(num_features, num_points)

    def __transition_block(self):
        return nn.Sequential(nn.Conv3d(in_channels=1, out_channels=1, kernel_size=3, stride=1, padding=(0, 1, 1)),
                             nn.BatchNorm3d(1),
                             nn.ReLU()                         
                             )
    
    def __final_block(self):
        return nn.Sequential(nn.Conv3d(in_channels=1, out_channels=1, kernel_size=(2, 3, 3), stride=1, padding=(0, 1, 1)),
                             nn.BatchNorm3d(1),
                             nn.ReLU()
                             )
    
    def forward(self, x):
        # Pass through transition layers and squeeze depth dim
        x = self.transition(x)
        x = torch.squeeze(x, dim=1)

        # Pass through pretrained ResNet-50
        return self.resnet(x)
