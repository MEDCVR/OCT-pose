import torch
import torch.nn as nn
from torchvision.models import efficientnet_b7

class EfficientNetB7Regression(nn.Module):
    def __init__(self, in_channels=16, dropout_rate=0.3):
        super().__init__()
        self.base = efficientnet_b7(pretrained=True)
        self.in_channels = in_channels
        
        # Custom input processing for OCT images
        original_conv = self.base.features[0][0]
        self.input_layer = nn.Sequential(
            nn.Conv2d(in_channels, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.Conv2d(64, original_conv.out_channels, 
                     kernel_size=original_conv.kernel_size,
                     stride=original_conv.stride,
                     padding=original_conv.padding)
        )
        
        # Replace first conv layer
        self.base.features[0][0] = self.input_layer
        
        # Get number of features before classifier
        num_features = self.base.classifier[1].in_features
        
        # Enhanced classifier for OCT-specific features
        self.base.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),  # Ensure proper spatial dimensions
            nn.Flatten(),  # Flatten to (batch_size, channels)
            nn.Linear(num_features, 512),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(256, 2)
        )
        
    def unfreeze_stages(self, num_stages=0):
        """Progressively unfreeze stages from last to first"""
        # Freeze all parameters
        for param in self.base.parameters():
            param.requires_grad = False
            
        # Always unfreeze classifier and input layer
        for layer in [self.base.classifier, self.input_layer]:
            for param in layer.parameters():
                param.requires_grad = True
                
        # Unfreeze last n stages
        if num_stages > 0:
            stages_to_unfreeze = list(self.base.features)[-num_stages:]
            for stage in stages_to_unfreeze:
                for param in stage.parameters():
                    param.requires_grad = True

    def forward(self, x):
        # Shape check
        if len(x.shape) != 4:
            raise ValueError(f"Expected 4D input (B,C,H,W), got {len(x.shape)}D")
        if x.shape[1] != self.in_channels:
            raise ValueError(f"Expected {self.in_channels} channels, got {x.shape[1]}")
        
        # Pass through base model
        features = self.base.features(x)
        # Pass through classifier
        return self.base.classifier(features)

# # Save the model
# torch.save(model.state_dict(), "efficientnet_b7_regression.pth")
#
# # Load the model
# # model.load_state_dict(torch.load("efficientnet_b7_regression.pth"))
# # model.eval()