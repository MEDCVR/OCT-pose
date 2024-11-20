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
            nn.Linear(256, 5)  # Output x, y, z, theta1, theta2
        )

    def forward(self, x):
        return self.base(x)

# Initialize the model
model = EfficientNetB7Regression()
print(model)
# criterion = nn.MSELoss()
# optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
#
# # Freeze base layers initially
# for param in model.base.features.parameters():
#     param.requires_grad = False
#
# # Training loop
# def train_model(model, dataloader, optimizer, criterion, num_epochs=10, device='cuda'):
#     model.to(device)
#     for epoch in range(num_epochs):
#         model.train()
#         running_loss = 0.0
#         for inputs, labels in dataloader:
#             inputs, labels = inputs.to(device), labels.to(device)
#
#             # Zero gradients
#             optimizer.zero_grad()
#
#             # Forward pass
#             outputs = model(inputs)
#             loss = criterion(outputs, labels)
#
#             # Backward pass and optimization
#             loss.backward()
#             optimizer.step()
#
#             running_loss += loss.item()
#
#         print(f"Epoch {epoch+1}/{num_epochs}, Loss: {running_loss/len(dataloader):.4f}")
#
# # Example training call
# # train_model(model, train_loader, optimizer, criterion, num_epochs=10)
#
# # Save the model
# torch.save(model.state_dict(), "efficientnet_b7_regression.pth")
#
# # Load the model
# # model.load_state_dict(torch.load("efficientnet_b7_regression.pth"))
# # model.eval()