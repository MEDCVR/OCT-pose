import torch
import torch.nn as nn
from torchvision.models import efficientnet_b7

# Load pretrained EfficientNet-B7
base_model = efficientnet_b7(pretrained=True)
print(base_model.classifier)
print("\n")
# Modify the classifier for regression
class EfficientNetB7Regression(nn.Module):
    def __init__(self):
        super(EfficientNetB7Regression, self).__init__()
        self.base = base_model
        self.base.classifier = nn.Sequential(
            nn.Linear(self.base.classifier[1].in_features, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 2)  # Output theta1, theta2
        )

    def forward(self, x):
        return self.base(x)


# # Save the model
# torch.save(model.state_dict(), "efficientnet_b7_regression.pth")
#
# # Load the model
# # model.load_state_dict(torch.load("efficientnet_b7_regression.pth"))
# # model.eval()