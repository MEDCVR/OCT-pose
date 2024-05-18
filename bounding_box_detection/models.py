import torch
import torch.nn as nn
import timm
import torch.nn.functional as F

class Pseudo3DResNet(nn.Module):

    def __init__(self, depth_dim, num_boxes):
        super().__init__()
        num_points = num_boxes * 6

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



class ResNet3D_Vanilla(nn.Module):
    def __init__(self, out_layers):
        super(ResNet3D_Vanilla, self).__init__()
        self.first = self.__First_Block(1, 1)
        self.contr1 = Contracting_Block(1)
        self.contr2 = Contracting_Block(2)
        self.contr3 = Contracting_Block(4)
        
        # Conv blocks
        self.conv1 = self.__Later_Conv(8, 16)
        self.conv2 = self.__Later_Conv(16, 32)
        self.conv3 = self.__Later_Conv(32, 64)
        
        self.fc = nn.Linear(64, out_layers)

    def __First_Block(self, inchannels, outchannels):
        return nn.Sequential(nn.Conv3d(inchannels, outchannels, kernel_size=3, stride=1, padding=1), 
                             nn.InstanceNorm3d(outchannels),
                             nn.ReLU())
    
    def __Later_Conv(self, in_channels, out_channels):
        return nn.Sequential(nn.Conv3d(in_channels, out_channels, kernel_size=3, stride=1, padding=0),
                             nn.BatchNorm3d(out_channels),
                             nn.ReLU())
    
    def forward(self, x):
        x = self.first(x)
        x = self.contr1(x)
        x = self.contr2(x)
        x = self.contr3(x)

        x = self.conv1(x)
        x = self.conv2(x)
        x = self.conv3(x)

        x = x.squeeze(dim=(2, 3, 4))
        
        return self.fc(x)
    
class Han_ResNet3D(nn.Module):

    def __init__(self, out_layers):
        super(Han_ResNet3D, self).__init__()
        self.firstblock = self.__First_Block(1, 8)
        self.contr1 = Contracting_Block(8, 8)
        self.contr2 = Contracting_Block(8, 16)
        self.contr3 = Contracting_Block(16, 32)
        self.contr4 = Contracting_Block(32, 64)
        self.contr5 = Contracting_Block(64, 128)
        self.contr6 = Contracting_Block(128, 256)

        self.fc = nn.Linear(256, out_layers)

    def __First_Block(self, inchannels, outchannels):
        return nn.Sequential(nn.Conv3d(inchannels, outchannels, kernel_size=3, stride=1, padding=1), 
                             nn.InstanceNorm3d(outchannels),
                             nn.ReLU())
    
    def forward(self, x):
        x = self.firstblock(x)
        x = self.contr1(x)
        x = self.contr2(x)
        x = self.contr3(x)
        x = self.contr4(x)
        x = self.contr5(x)
        x = self.contr6(x)
        # Global average pooling
        x = x.mean([2,3,4])

        return self.fc(x)


class ResNet3D(nn.Module):
    def __init__(self, block, layers, num_classes = 10):
        super(ResNet3D, self).__init__()
        self.inplanes = 64
        self.conv1 = nn.Sequential(
                        nn.Conv3d(1, 64, kernel_size = 3, stride = 1, padding = 1),
                        nn.InstanceNorm3d(64),
                        nn.ReLU())
        
        make_layer = self._make_layer
        if block == Contracting_Block:
            make_layer = self._make_layer_Han
        
        self.layer0 = make_layer(block, 64, layers[0], stride = 1)
        self.layer1 = make_layer(block, 128, layers[1], stride = 2)
        self.layer2 = make_layer(block, 256, layers[2], stride = 2)
        self.layer3 = make_layer(block, 512, layers[3], stride = 2)
        self.avgpool = nn.AvgPool3d(7, stride=1)
        self.fc = nn.Linear(512, num_classes)
        
    def _make_layer(self, block, planes, blocks, stride=1):
        downsample = None
        if stride != 1 or self.inplanes != planes:
            
            downsample = nn.Sequential(
                nn.Conv3d(self.inplanes, planes, kernel_size=1, stride=stride),
                nn.InstanceNorm3d(planes),
            )
        layers = []
        layers.append(block(self.inplanes, planes, stride, downsample))
        self.inplanes = planes
        for i in range(1, blocks):
            layers.append(block(self.inplanes, planes))

        return nn.Sequential(*layers)
    
    def _make_layer_Han(self, block, planes, blocks, stride=1):

        layers = []
        layers.append(block(self.inplanes, planes, stride=stride))
        self.inplanes = planes
        for i in range(1, blocks):
            layers.append(block(self.inplanes, planes))

        return nn.Sequential(*layers)    
    
    def forward(self, x):
        x = self.conv1(x)
        #x = self.maxpool(x)

        x = self.layer0(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)

        x = self.avgpool(x)
        x = x.view(x.size(0), -1)
        x = self.fc(x)

        return x
    
def get_resnet_layers(num_layers='18'):
    if num_layers=='18':
        blocks = [2, 2, 2, 2]
    elif num_layers=='34':
        blocks = [3, 4, 6, 3]
    
    return blocks

class ResidualBlock(nn.Module):
    def __init__(self, in_channels, out_channels, stride = 1, downsample = None):
        super(ResidualBlock, self).__init__()
        self.conv1 = nn.Sequential(
                        nn.Conv3d(in_channels, out_channels, kernel_size = 3, stride = stride, padding = 1),
                        nn.InstanceNorm3d(out_channels),
                        nn.ReLU())
        self.conv2 = nn.Sequential(
                        nn.Conv3d(out_channels, out_channels, kernel_size = 3, stride = 1, padding = 1),
                        nn.InstanceNorm3d(out_channels))
        self.downsample = downsample
        self.relu = nn.ReLU()
        self.out_channels = out_channels
        
    def forward(self, x):
        residual = x
        out = self.conv1(x)
        out = self.conv2(out)
        if self.downsample:
            residual = self.downsample(x)
        out += residual
        out = self.relu(out)
        return out

class Contracting_Block(nn.Module):
    def __init__(self, in_channels, out_channels, stride = 1):
        super(Contracting_Block, self).__init__()

        self.identity = True
        if stride != 1:
            self.identity = False

        self.conv1 = nn.Conv3d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1)
        self.conv2 = nn.Conv3d(out_channels, out_channels, kernel_size=3, stride=1, padding=1)
        self.instace_norm = nn.InstanceNorm3d(out_channels)
        self.ReLU = nn.ReLU()
        

    def forward(self, x):
        if self.identity:
            residual = x
            x = self.conv1(x)
        else:
            x = self.conv1(x)
            residual = x
        x = self.instace_norm(x)
        x = self.ReLU(x)
        x = self.conv2(x)
        x += residual
        x = self.instace_norm(x)
        x = self.ReLU(x)
        return x
    

