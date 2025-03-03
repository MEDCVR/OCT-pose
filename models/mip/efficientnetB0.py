import torch
import torch.nn as nn
from torchvision.models import efficientnet_b0  # or b1, b2, etc.

class EfficientNetB0Regression(nn.Module):  # Renamed class
    def __init__(self, **kwargs):
        super().__init__()
        self.base = efficientnet_b0(pretrained=True)  # Using B0
        
        in_channels = kwargs['in_channels']
        dropout_rate = kwargs['model_config'].dropout_rate

       # Ensure intermediate channels is at least 1
        intermediate_channels = max(1, in_channels // 4)
        
        # Channel attention module with fixed intermediate size
        self.channel_attention = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(in_channels, intermediate_channels, kernel_size=1),
            nn.ReLU(),
            nn.Conv2d(intermediate_channels, in_channels, kernel_size=1),
            nn.Sigmoid()
        )
        
        # Input layer with same structure
        self.input_layer = nn.Conv2d(
            in_channels,
            self.base.features[0][0].out_channels,  # B0 has different out_channels
            kernel_size=self.base.features[0][0].kernel_size,
            stride=self.base.features[0][0].stride,
            padding=self.base.features[0][0].padding,
            bias=False
        )
        
        # Replace first conv layer
        self.base.features[0][0] = self.input_layer
        
        # Adjust classifier (B0 has different feature dimensions)
        num_features = self.base.classifier[1].in_features  # Will be smaller for B0
        self.base.classifier = nn.Sequential(
            nn.Linear(num_features, 256),  # Reduced intermediate dimensions
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(128, 24)
        )

    def unfreeze_stages(self, num_stages=0):
        """Unfreeze the last `num_stages` stages of the EfficientNet backbone."""
        # Freeze all parameters
        for param in self.base.parameters():
            param.requires_grad = False

        # Always unfreeze classifier and input layer
        for param in self.base.classifier.parameters():
            param.requires_grad = True
        for param in self.input_layer.parameters():
            param.requires_grad = True

        # Unfreeze the last `num_stages` layers in `features`
        if num_stages > 0:
            stages = list(self.base.features.children())
            for stage in stages[-num_stages:]:
                for param in stage.parameters():
                    param.requires_grad = True

    def forward(self, x):
        # Apply channel attention
        attn = self.channel_attention(x)
        x = x * attn
        x = self.base.features(x)
        x = self.base.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.base.classifier(x)
        return x