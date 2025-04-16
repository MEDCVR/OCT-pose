import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.nn.functional as F
from torchvision.models import efficientnet_b0  # or b1, b2, etc.

# --------------------------
# Multi-Head Attention Fusion Module
# --------------------------
class MultiViewAttentionFusion(nn.Module):
    """
    Takes per-view features (shape: [B, num_views, feature_dim]),
    applies multi-head self-attention, computes per-view confidences,
    and outputs a fused feature via weighted summation.
    """
    def __init__(self, feature_dim, num_heads=1):
        super(MultiViewAttentionFusion, self).__init__()
        self.multihead_attn = nn.MultiheadAttention(embed_dim=feature_dim, num_heads=num_heads, batch_first=True)
        self.fc_conf = nn.Linear(feature_dim, 1)
    
    def forward(self, view_features):
        # view_features: [B, num_views, feature_dim]
        attn_output, attn_weights = self.multihead_attn(view_features, view_features, view_features)
        # Compute raw confidence scores per view; shape: [B, num_views, 1]
        conf_scores = self.fc_conf(attn_output)
        # Squeeze and apply softmax over the view dimension: [B, num_views]
        confidences = F.softmax(conf_scores.squeeze(-1), dim=1)
        # Fuse features: weighted sum over views, result shape: [B, feature_dim]
        fused_feature = torch.sum(view_features * confidences.unsqueeze(-1), dim=1)
        return fused_feature, confidences, attn_weights

# --------------------------
# EfficientNetB0Regression with Multi-View Fusion Option
# --------------------------

class MultiViewAttentionFusion(nn.Module):
    """
    Takes per-view features (shape: [B, num_views, feature_dim]),
    applies multi-head self-attention, computes per-view confidences,
    and outputs a fused feature via weighted summation.
    """
    def __init__(self, feature_dim, num_heads=1):
        super(MultiViewAttentionFusion, self).__init__()
        self.multihead_attn = nn.MultiheadAttention(embed_dim=feature_dim, num_heads=num_heads, batch_first=True)
        self.fc_conf = nn.Linear(feature_dim, 1)
    
    def forward(self, view_features):
        # view_features: [B, num_views, feature_dim]
        attn_output, attn_weights = self.multihead_attn(view_features, view_features, view_features)
        # Compute raw confidence scores per view; shape: [B, num_views, 1]
        conf_scores = self.fc_conf(attn_output)
        # Squeeze and apply softmax over the view dimension: [B, num_views]
        confidences = F.softmax(conf_scores.squeeze(-1), dim=1)
        # Fuse features: weighted sum over views, result shape: [B, feature_dim]
        fused_feature = torch.sum(view_features * confidences.unsqueeze(-1), dim=1)
        return fused_feature, confidences, attn_weights

# --------------------------
# EfficientNetB0Regression with Multi-View Fusion Option
# --------------------------
class EfficientNetB0Regression(nn.Module):
    def __init__(self, **kwargs):
        super().__init__()
        # Check if we are in multi-view mode
        self.multi_view = kwargs.get('num_views', None) is not None
        self.model_config = kwargs['model_config']
        # Check if we are in multi-view mode
        self.multi_view = kwargs.get('num_views', None) is not None
        self.model_config = kwargs['model_config']
        output_channels = kwargs['out_channels']
        dropout_rate = self.model_config.dropout_rate

        if not self.multi_view:
            # --- Single-view mode (original implementation) ---
            in_channels = kwargs['in_channels']
            # Channel attention module based on in_channels
            self.channel_attention = nn.Sequential(
                nn.AdaptiveAvgPool2d(1),
                nn.Conv2d(in_channels, max(1, in_channels // 4), kernel_size=1),
                nn.ReLU(),
                nn.Conv2d(max(1, in_channels // 4), in_channels, kernel_size=1),
                nn.Sigmoid()
            )
            # Input layer with same structure as in pretrained EfficientNetB0
            self.input_layer = nn.Conv2d(
                in_channels,
                efficientnet_b0(pretrained=True).features[0][0].out_channels,
                kernel_size=efficientnet_b0(pretrained=True).features[0][0].kernel_size,
                stride=efficientnet_b0(pretrained=True).features[0][0].stride,
                padding=efficientnet_b0(pretrained=True).features[0][0].padding,
                bias=False
            )
            # Load the pretrained EfficientNetB0 and replace the first conv layer
            self.base = efficientnet_b0(pretrained=True)
            self.base.features[0][0] = self.input_layer
            # Adjust classifier: use output_channels instead of fixed output size
            num_features = self.base.classifier[1].in_features
            self.base.classifier = nn.Sequential(
                nn.Linear(num_features, 256),
                nn.ReLU(),
                nn.Dropout(dropout_rate),
                nn.Linear(256, 128),
                nn.ReLU(),
                nn.Dropout(dropout_rate),
                nn.Linear(128, output_channels)
            )
        else:
            # --- Multi-view mode ---
            self.num_views = kwargs['num_views']
            in_channels = kwargs['in_channels']
            # Compute number of channels per view
            self.view_channels = in_channels // self.num_views

            # Build a channel attention module for each view (input channels = view_channels)
            self.channel_attention = nn.Sequential(
                nn.AdaptiveAvgPool2d(1),
                nn.Conv2d(self.view_channels, max(1, self.view_channels // 4), kernel_size=1),
                nn.ReLU(),
                nn.Conv2d(max(1, self.view_channels // 4), self.view_channels, kernel_size=1),
                nn.Sigmoid()
            )
            # If view_channels is not 3 (pretrained backbone expects 3 channels), map to 3 channels.
            if self.view_channels != 3:
                self.view_mapping = nn.Conv2d(self.view_channels, 3, kernel_size=1)
            else:
                self.view_mapping = nn.Identity()
            # Create the pretrained EfficientNetB0 backbone (feature extractor only)
            base_model = efficientnet_b0(pretrained=True)
            # We use the features and average pooling as our per-view feature extractor.
            self.feature_extractor = nn.Sequential(
                *base_model.features,
                base_model.avgpool  # typically outputs [B, num_features, 1, 1]
            )
            num_features = base_model.classifier[1].in_features
            # Regression head for final keypoint prediction
            self.reg_head = nn.Sequential(
                nn.Flatten(),
                nn.Linear(num_features, 256),
                nn.ReLU(),
                nn.Dropout(dropout_rate),
                nn.Linear(256, 128),
                nn.ReLU(),
                nn.Dropout(dropout_rate),
                nn.Linear(128, output_channels)
            )
            # Multi-head attention fusion module to fuse per-view features.
            self.fusion = MultiViewAttentionFusion(feature_dim=num_features, num_heads=1)
        dropout_rate = self.model_config.dropout_rate

        if not self.multi_view:
            # --- Single-view mode (original implementation) ---
            in_channels = kwargs['in_channels']
            # Channel attention module based on in_channels
            self.channel_attention = nn.Sequential(
                nn.AdaptiveAvgPool2d(1),
                nn.Conv2d(in_channels, max(1, in_channels // 4), kernel_size=1),
                nn.ReLU(),
                nn.Conv2d(max(1, in_channels // 4), in_channels, kernel_size=1),
                nn.Sigmoid()
            )
            # Input layer with same structure as in pretrained EfficientNetB0
            self.input_layer = nn.Conv2d(
                in_channels,
                efficientnet_b0(pretrained=True).features[0][0].out_channels,
                kernel_size=efficientnet_b0(pretrained=True).features[0][0].kernel_size,
                stride=efficientnet_b0(pretrained=True).features[0][0].stride,
                padding=efficientnet_b0(pretrained=True).features[0][0].padding,
                bias=False
            )
            # Load the pretrained EfficientNetB0 and replace the first conv layer
            self.base = efficientnet_b0(pretrained=True)
            self.base.features[0][0] = self.input_layer
            # Adjust classifier: use output_channels instead of fixed output size
            num_features = self.base.classifier[1].in_features
            self.base.classifier = nn.Sequential(
                nn.Linear(num_features, 256),
                nn.ReLU(),
                nn.Dropout(dropout_rate),
                nn.Linear(256, 128),
                nn.ReLU(),
                nn.Dropout(dropout_rate),
                nn.Linear(128, output_channels)
            )
        else:
            # --- Multi-view mode ---
            self.num_views = kwargs['num_views']
            in_channels = kwargs['in_channels']
            # Compute number of channels per view
            self.view_channels = in_channels // self.num_views

            # Build a channel attention module for each view (input channels = view_channels)
            self.channel_attention = nn.Sequential(
                nn.AdaptiveAvgPool2d(1),
                nn.Conv2d(self.view_channels, max(1, self.view_channels // 4), kernel_size=1),
                nn.ReLU(),
                nn.Conv2d(max(1, self.view_channels // 4), self.view_channels, kernel_size=1),
                nn.Sigmoid()
            )
            # If view_channels is not 3 (pretrained backbone expects 3 channels), map to 3 channels.
            if self.view_channels != 3:
                self.view_mapping = nn.Conv2d(self.view_channels, 3, kernel_size=1)
            else:
                self.view_mapping = nn.Identity()
            # Create the pretrained EfficientNetB0 backbone (feature extractor only)
            base_model = efficientnet_b0(pretrained=True)
            # We use the features and average pooling as our per-view feature extractor.
            self.feature_extractor = nn.Sequential(
                *base_model.features,
                base_model.avgpool  # typically outputs [B, num_features, 1, 1]
            )
            num_features = base_model.classifier[1].in_features
            # Regression head for final keypoint prediction
            self.reg_head = nn.Sequential(
                nn.Flatten(),
                nn.Linear(num_features, 256),
                nn.ReLU(),
                nn.Dropout(dropout_rate),
                nn.Linear(256, 128),
                nn.ReLU(),
                nn.Dropout(dropout_rate),
                nn.Linear(128, output_channels)
            )
            # Multi-head attention fusion module to fuse per-view features.
            self.fusion = MultiViewAttentionFusion(feature_dim=num_features, num_heads=1)

    def unfreeze_stages(self, num_stages=0):
        if not self.multi_view:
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
        else:
            # In multi-view mode, unfreeze all parts as needed.
            for param in self.feature_extractor.parameters():
                param.requires_grad = True
            for param in self.reg_head.parameters():
                param.requires_grad = True
            for param in self.fusion.parameters():
                param.requires_grad = True
            for param in self.channel_attention.parameters():
                param.requires_grad = True
            for param in self.view_mapping.parameters():
                param.requires_grad = True
        if not self.multi_view:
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
        else:
            # In multi-view mode, unfreeze all parts as needed.
            for param in self.feature_extractor.parameters():
                param.requires_grad = True
            for param in self.reg_head.parameters():
                param.requires_grad = True
            for param in self.fusion.parameters():
                param.requires_grad = True
            for param in self.channel_attention.parameters():
                param.requires_grad = True
            for param in self.view_mapping.parameters():
                param.requires_grad = True

    def forward(self, x):
        if not self.multi_view:
            # --- Single-view forward (original) ---
            attn = self.channel_attention(x)
            x = x * attn
            x = self.base.features(x)
            x = self.base.avgpool(x)
            x = torch.flatten(x, 1)
            x = self.base.classifier(x)
            return x
        else:
            # --- Multi-view forward ---
            # Input x shape: [B, in_channels, H, W] with in_channels = num_views * view_channels
            B, C, H, W = x.shape
            # Reshape x to [B, num_views, view_channels, H, W]
            x = x.view(B, self.num_views, self.view_channels, H, W)
            view_features = []
            # Process each view individually
            for i in range(self.num_views):
                view_i = x[:, i, :, :, :]  # shape: [B, view_channels, H, W]
                # Apply channel attention on this view
                attn_i = self.channel_attention(view_i)
                view_i = view_i * attn_i
                # Map to 3 channels if necessary
                view_i = self.view_mapping(view_i)
                # Extract features using the shared backbone
                feat_i = self.feature_extractor(view_i)  # shape: [B, num_features, 1, 1]
                feat_i = feat_i.view(B, -1)  # shape: [B, num_features]
                view_features.append(feat_i.unsqueeze(1))  # shape: [B, 1, num_features]
            # Concatenate per-view features: [B, num_views, num_features]
            view_features = torch.cat(view_features, dim=1)
            # Fuse features using multi-head attention fusion module
            fused_feature, confidences, attn_weights = self.fusion(view_features)
            # Predict final keypoints using regression head
            pred = self.reg_head(fused_feature)
            return pred
