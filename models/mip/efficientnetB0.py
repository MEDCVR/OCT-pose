import torch
import torch.nn as nn
import torch.nn.functional as F
import math

# Assume mip_cfg exists or create a placeholder if running standalone
class MockModelConfig:
    def __init__(self, dropout_rate=0.3):
        self.dropout_rate = dropout_rate

# Assume cfg exists for conditional logic in example
class MockMainConfig:
    def __init__(self, mip_regression=False, num_keypoints=8):
        self.mip_regression = mip_regression
        self.num_keypoints = num_keypoints

cfg = MockMainConfig(mip_regression=False, num_keypoints=8) # Example: Keypoint mode

# --------------------------
# Basic Residual Block (Unchanged)
# --------------------------
class BasicBlock(nn.Module):
    expansion = 1
    def __init__(self, in_planes, planes, stride=1):
        super(BasicBlock, self).__init__()
        self.conv1 = nn.Conv2d(in_planes, planes, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.conv2 = nn.Conv2d(planes, planes, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)
        self.shortcut = nn.Sequential()
        if stride != 1 or in_planes != self.expansion*planes:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_planes, self.expansion*planes, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(self.expansion*planes)
            )
    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += self.shortcut(x)
        out = F.relu(out)
        return out

# --------------------------
# Custom CNN Backbone (ViewFeatureExtractor)
# Expects view_channels=1, consistent with new understanding.
# --------------------------
class ViewFeatureExtractor(nn.Module):
    def __init__(self, block, num_blocks, initial_planes=64, view_channels=1):
        super(ViewFeatureExtractor, self).__init__()
        if view_channels != 1:
             raise ValueError(f"ViewFeatureExtractor requires view_channels=1, got {view_channels}")
        self.in_planes = initial_planes
        self.conv1 = nn.Conv2d(1, initial_planes, kernel_size=3, stride=1, padding=1, bias=False) # Input is 1 channel
        self.bn1 = nn.BatchNorm2d(initial_planes)
        self.layer1 = self._make_layer(block, initial_planes, num_blocks[0], stride=1)
        self.layer2 = self._make_layer(block, initial_planes*2, num_blocks[1], stride=2)
        self.layer3 = self._make_layer(block, initial_planes*4, num_blocks[2], stride=2)
        self.layer4 = self._make_layer(block, initial_planes*8, num_blocks[3], stride=2)
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.feature_dim = initial_planes * 8 * block.expansion
    def _make_layer(self, block, planes, num_blocks, stride):
        strides = [stride] + [1]*(num_blocks-1)
        layers = []
        for current_stride in strides:
            layers.append(block(self.in_planes, planes, current_stride))
            self.in_planes = planes * block.expansion
        return nn.Sequential(*layers)
    def forward(self, x):
        # Input x: [B, 1, H, W]
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.layer1(out); out = self.layer2(out); out = self.layer3(out); out = self.layer4(out)
        out = self.avgpool(out)
        out = torch.flatten(out, 1)
        return out

# --------------------------
# Multi-Head Attention Fusion Module (Unchanged Internally)
# --------------------------
class MultiViewAttentionFusion(nn.Module):
    def __init__(self, feature_dim, num_heads=1):
        super(MultiViewAttentionFusion, self).__init__()
        self.num_heads = num_heads
        if feature_dim == 0: raise ValueError("feature_dim cannot be 0")
        if feature_dim % num_heads != 0:
            original_dim = feature_dim
            feature_dim = max(num_heads, (feature_dim // num_heads) * num_heads)
            print(f"Warning: MultiViewAttentionFusion adjusted feature_dim from {original_dim} to {feature_dim} "
                  f"to be divisible by num_heads={num_heads}")
        self.multihead_attn = nn.MultiheadAttention(embed_dim=feature_dim, num_heads=num_heads, batch_first=True)
        self.fc_conf = nn.Linear(feature_dim, 1)
        self.embed_dim = feature_dim
    def forward(self, view_features):
        if view_features.shape[-1] != self.embed_dim:
             raise ValueError(f"Feature dimension mismatch ({view_features.shape[-1]} vs {self.embed_dim}) in MultiViewAttentionFusion forward pass.")
        attn_output, attn_weights_raw = self.multihead_attn(view_features, view_features, view_features)
        conf_scores = self.fc_conf(attn_output)
        confidences = F.softmax(conf_scores.squeeze(-1), dim=1)
        fused_feature = torch.sum(view_features * confidences.unsqueeze(-1), dim=1)
        return fused_feature, confidences, attn_weights_raw

# --------------------------
# Main Multi-View Pose Network - Derives num_views from in_channels
# --------------------------
class MultiViewPoseNet(nn.Module):
    def __init__(self, **kwargs):
        super().__init__()

        # --- Extract configuration ---
        # num_views is no longer expected in kwargs
        self.num_views = kwargs.get('in_channels') # Number of views IS the number of input channels
        self.output_values = kwargs.get('out_channels')
        model_config = kwargs.get('model_config')

        # --- Validate required kwargs ---
        if self.num_views is None: raise ValueError("Missing 'in_channels' in kwargs (used as num_views)")
        if self.output_values is None: raise ValueError("Missing 'out_channels' in kwargs")
        if model_config is None: raise ValueError("Missing 'model_config' in kwargs")
        if self.num_views <= 0: raise ValueError("'in_channels' (num_views) must be positive")

        # Each channel IS a view, so view_channels is implicitly 1
        self.view_channels = 1

        # --- Get optional hyperparameters ---
        dropout_rate = getattr(model_config, 'dropout_rate', 0.3)
        backbone_blocks = kwargs.get('backbone_blocks', [2, 2, 2, 2])
        backbone_initial_planes = kwargs.get('backbone_initial_planes', 64)
        fusion_heads = kwargs.get('fusion_heads', 1)

        # --- Instantiate Modules ---
        self.backbone = ViewFeatureExtractor(
            block=BasicBlock,
            num_blocks=backbone_blocks,
            initial_planes=backbone_initial_planes,
            view_channels=self.view_channels # Pass 1
        )
        feature_dim = self.backbone.feature_dim

        self.fusion = MultiViewAttentionFusion(
            feature_dim=feature_dim,
            num_heads=fusion_heads
        )
        fusion_output_dim = self.fusion.embed_dim

        # Regression Head
        self.reg_head = nn.Sequential(
            nn.Linear(fusion_output_dim, fusion_output_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(fusion_output_dim // 2, self.output_values)
        )

        self._initialize_weights()

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, (nn.BatchNorm2d, nn.GroupNorm)):
                nn.init.constant_(m.weight, 1); nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                if m.bias is not None: nn.init.constant_(m.bias, 0)

    def forward(self, x):
        """
        Input x: Tensor of shape [B, C, H, W], where C = num_views (in_channels)
        Output:
            - predictions: Tensor of shape [B, out_channels] (flat vector)
            - confidences: Tensor of shape [B, num_views] (optional)
        """
        B, C, H, W = x.shape
        # Input validation: Check if number of channels matches self.num_views derived from in_channels
        if C != self.num_views:
             raise ValueError(f"Input tensor has {C} channels, but expected {self.num_views} based on 'in_channels' kwarg.")

        # --- Per-View Feature Extraction ---
        view_features_list = []
        # Iterate through the channel dimension (dim=1), treating each channel as a view
        for i in range(self.num_views):
            # Select the i-th channel, keeping dims: [B, 1, H, W]
            # This is the single view (single channel) input for the backbone
            view_i = x[:, i:i+1, :, :]
            feat_i = self.backbone(view_i) # Shape: [B, feature_dim]
            view_features_list.append(feat_i.unsqueeze(1)) # Shape: [B, 1, feature_dim]

        # Concatenate features: [B, num_views, feature_dim]
        view_features = torch.cat(view_features_list, dim=1)

        # --- Attention Fusion ---
        fused_feature, confidences, _ = self.fusion(view_features) # [B, fusion_output_dim]

        # --- Regression ---
        predictions_flat = self.reg_head(fused_feature) # Shape: [B, output_values]

        # --- Return flat predictions ---
        return predictions_flat #, confidences


# --- Example Usage Simulating Your Config ---
if __name__ == '__main__':

    mip_cfg = MockModelConfig(dropout_rate=0.25)
    cfg.mip_regression = False
    cfg.num_keypoints = 11
    num_coords_sim = 3
    simulated_out_channels = 8 if cfg.mip_regression else cfg.num_keypoints * num_coords_sim

    # *** KWARGS based on FINAL understanding ***
    example_kwargs = {
        'in_channels' : 100, # This IS the number of views
        'out_channels' : simulated_out_channels,
        'model_config' : mip_cfg,
        # 'num_views' is NO LONGER needed here
        # Optional internal overrides:
        'backbone_blocks': [1, 1, 1, 1],
        'backbone_initial_planes': 32,
        'fusion_heads': 4,
    }

    batch_size = 4
    img_h, img_w = 128, 128

    # Create dummy input data: [B, C, H, W] where C = in_channels = num_views
    dummy_input = torch.randn(batch_size, example_kwargs['in_channels'], img_h, img_w)

    print("--- Model Kwargs (num_views derived from in_channels) ---")
    print(example_kwargs)
    print("-" * 60)

    # Instantiate the model
    try:
        model = MultiViewPoseNet(**example_kwargs)
        print(f"Model instantiated successfully. num_views inferred as {model.num_views}")

        print(model)
        final_backbone_dim = model.backbone.feature_dim
        fusion_embed_dim = model.fusion.embed_dim
        print(f"\nFinal Backbone Feature Dimension: {final_backbone_dim}")
        print(f"Fusion Module Effective Embedding Dim: {fusion_embed_dim}")
        print(f"Regression Head Output Features: {model.reg_head[-1].out_features}")

        # Check divisibility
        if final_backbone_dim % example_kwargs.get('fusion_heads', 1) != 0:
             print(f"\n--- POTENTIAL ISSUE ---")
             print(f"Warning: Final backbone feature_dim ({final_backbone_dim}) "
                   f"is not divisible by fusion_heads ({example_kwargs.get('fusion_heads', 1)}).")
             print(f"Fusion module adjusted embed_dim to {fusion_embed_dim}.")
             print(f"-----------------------\n")

        # Forward pass
        predictions = model(dummy_input)

        print(f"\nInput shape: {dummy_input.shape}") # Should be [B, 100, H, W]
        print(f"Output predictions shape: {predictions.shape}") # Should be [B, 24]

    except ValueError as e:
        print(f"\n--- CONFIGURATION ERROR ---")
        print(f"Error during model instantiation or forward pass: {e}")
        print("---------------------------\n")