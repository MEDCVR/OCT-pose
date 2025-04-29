import torch
import torch.nn as nn
import torch.nn.functional as F
import math

# --- Helper Module (ConvBNReLU - unchanged) ---
class ConvBNReLU(nn.Sequential):
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, groups=1):
        if isinstance(kernel_size, int):
            padding = (kernel_size - 1) // 2
        else: # Assuming tuple (kh, kw)
             padding = ((kernel_size[0] - 1) // 2, (kernel_size[1] - 1) // 2)

        super(ConvBNReLU, self).__init__(
            nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding=padding, groups=groups, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

# --- Core Inception Block (InceptionBlock2D - unchanged) ---
class InceptionBlock2D(nn.Module):
    def __init__(self, in_channels, out_channels_proj, path1_ch, path2_ch_1x1, path2_ch_3x3, path3_ch_1x1, path3_ch_3x3, stride=1, scale=0.2):
        super().__init__()
        self.stride = stride
        self.scale = scale
        self.out_channels_proj = out_channels_proj

        # --- Path 1: 1x1 Convolution ---
        self.path1 = ConvBNReLU(in_channels, path1_ch, kernel_size=1, stride=stride)

        # --- Path 2: 1x1 -> 3x3 Convolution ---
        self.path2_1 = ConvBNReLU(in_channels, path2_ch_1x1, kernel_size=1)
        self.path2_2 = ConvBNReLU(path2_ch_1x1, path2_ch_3x3, kernel_size=3, stride=stride)

        # --- Path 3: 1x1 -> 3x3 -> 3x3 Convolution ---
        self.path3_1 = ConvBNReLU(in_channels, path3_ch_1x1, kernel_size=1)
        self.path3_2 = ConvBNReLU(path3_ch_1x1, path3_ch_3x3, kernel_size=3)
        self.path3_3 = ConvBNReLU(path3_ch_3x3, path3_ch_3x3, kernel_size=3, stride=stride)

        # --- Projection Layer after Concatenation ---
        concat_channels = path1_ch + path2_ch_3x3 + path3_ch_3x3
        self.conv_proj = nn.Sequential(
            nn.Conv2d(concat_channels, out_channels_proj, kernel_size=1, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(out_channels_proj)
        )

        # --- Shortcut Connection ---
        self.shortcut = nn.Sequential()
        if stride != 1 or in_channels != self.out_channels_proj:
            layers = []
            if stride != 1:
                layers.append(nn.AvgPool2d(kernel_size=stride, stride=stride, padding=0))
            layers.append(nn.Conv2d(in_channels, self.out_channels_proj, kernel_size=1, stride=1, padding=0, bias=False))
            layers.append(nn.BatchNorm2d(self.out_channels_proj))
            self.shortcut = nn.Sequential(*layers)

        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        out1 = self.path1(x)
        out2 = self.path2_2(self.path2_1(x))
        out3 = self.path3_3(self.path3_2(self.path3_1(x)))
        concat_out = torch.cat((out1, out2, out3), dim=1)
        projected_out = self.conv_proj(concat_out)
        shortcut_out = self.shortcut(x)
        output = self.scale * projected_out + shortcut_out
        output = self.relu(output)
        return output


# --- Main Network (MODIFIED __init__) ---
class Inception2DNet(nn.Module):
    """
    PyTorch implementation of the 2D Inception network based on Gessert et al. (2018).
    Designed for 2D inputs like MIPs. Uses kwargs to set output channels.
    """
    # def __init__(self, in_channels=3, num_outputs=6, **kwargs): # OLD Signature
    def __init__(self, in_channels=3, **kwargs):                  # NEW Signature
        """
        Args:
            in_channels (int): Number of input channels (e.g., 3 for RGB or 1/2/3 for MIPs).
            **kwargs: Must contain 'out_channels' specifying the number of output values.
                      Can contain additional configuration if needed in the future.
        """
        super().__init__()

        # --- Extract configuration ---
        # Use kwargs.get() to fetch 'out_channels', provide a default (e.g., 6)
        self.num_outputs = kwargs.get('out_channels', 6)
        # You could extract other parameters similarly if needed:
        # self.some_other_param = kwargs.get('some_other_param_key', default_value)

        # Parameters inspired by Figure 7 and Table 1 (adapted to 2D)
        # (These channel counts are examples, adjust as needed)
        initial_fm = 64
        mod1_red_proj = 160; mod1_red_p1 = 32; mod1_red_p2_1 = 32; mod1_red_p2_3 = 48; mod1_red_p3_1 = 32; mod1_red_p3_3 = 48
        mod1_norm_proj = 160; mod1_norm_p1 = 32; mod1_norm_p2_1 = 32; mod1_norm_p2_3 = 48; mod1_norm_p3_1 = 32; mod1_norm_p3_3 = 48
        mod2_red_proj = 210; mod2_red_p1 = 42; mod2_red_p2_1 = 42; mod2_red_p2_3 = 64; mod2_red_p3_1 = 42; mod2_red_p3_3 = 64
        mod2_norm_proj = 210; mod2_norm_p1 = 42; mod2_norm_p2_1 = 42; mod2_norm_p2_3 = 64; mod2_norm_p3_1 = 42; mod2_norm_p3_3 = 64
        num_norm_blocks_mod1 = 3
        num_norm_blocks_mod2 = 4

        # --- Initial Convolutional Layers ---
        self.initial_block = nn.Sequential(
            ConvBNReLU(in_channels, 48, kernel_size=3, stride=1),
            ConvBNReLU(48, initial_fm, kernel_size=3, stride=2),
            ConvBNReLU(initial_fm, initial_fm, kernel_size=3, stride=1),
            ConvBNReLU(initial_fm, initial_fm, kernel_size=3, stride=1),
            ConvBNReLU(initial_fm, initial_fm, kernel_size=3, stride=1)
        )
        current_channels = initial_fm

        # --- Inception Modules ---
        # Module 1
        module1_layers = []
        module1_layers.append(
            InceptionBlock2D(current_channels, mod1_red_proj, mod1_red_p1, mod1_red_p2_1, mod1_red_p2_3, mod1_red_p3_1, mod1_red_p3_3, stride=2)
        )
        current_channels = mod1_red_proj
        for _ in range(num_norm_blocks_mod1):
            module1_layers.append(
                InceptionBlock2D(current_channels, mod1_norm_proj, mod1_norm_p1, mod1_norm_p2_1, mod1_norm_p2_3, mod1_norm_p3_1, mod1_norm_p3_3, stride=1)
            )
            current_channels = mod1_norm_proj
        self.module1 = nn.Sequential(*module1_layers)

        # Module 2
        module2_layers = []
        module2_layers.append(
             InceptionBlock2D(current_channels, mod2_red_proj, mod2_red_p1, mod2_red_p2_1, mod2_red_p2_3, mod2_red_p3_1, mod2_red_p3_3, stride=2)
        )
        current_channels = mod2_red_proj
        for _ in range(num_norm_blocks_mod2):
             module2_layers.append(
                InceptionBlock2D(current_channels, mod2_norm_proj, mod2_norm_p1, mod2_norm_p2_1, mod2_norm_p2_3, mod2_norm_p3_1, mod2_norm_p3_3, stride=1)
             )
             current_channels = mod2_norm_proj
        self.module2 = nn.Sequential(*module2_layers)

        # --- Final Layers ---
        self.global_avg_pool = nn.AdaptiveAvgPool2d((1, 1))
        # Use the self.num_outputs extracted from kwargs here
        self.fc = nn.Linear(current_channels, self.num_outputs)

        self._initialize_weights()

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.constant_(m.bias, 0)

    def forward(self, x):
        x = self.initial_block(x)
        x = self.module1(x)
        x = self.module2(x)
        x = self.global_avg_pool(x)
        x = torch.flatten(x, 1)
        x = self.fc(x)
        return x

# --- Example Usage (MODIFIED Instantiation) ---
if __name__ == '__main__':
    # Configuration
    input_channels = 3
    num_pose_outputs = 6
    num_class_outputs = 10
    image_size_h = 128
    image_size_w = 128
    batch_size = 4

    # Create dummy input tensor
    dummy_input = torch.randn(batch_size, input_channels, image_size_h, image_size_w)

    # Instantiate the model using the 'out_channels' keyword argument
    # model = Inception2DNet(in_channels=input_channels, num_outputs=num_pose_outputs) # OLD
    model_pose = Inception2DNet(in_channels=input_channels, out_channels=num_pose_outputs) # NEW
    model_cls = Inception2DNet(in_channels=input_channels, out_channels=num_class_outputs) # NEW

    # Print model summary (optional)
    try:
        from torchinfo import summary
        print("--- Pose Model Summary ---")
        summary(model_pose, input_size=(batch_size, input_channels, image_size_h, image_size_w), depth=4) # Limit depth for brevity
        print("\n--- Classification Model Summary ---")
        summary(model_cls, input_size=(batch_size, input_channels, image_size_h, image_size_w), depth=4)
    except ImportError:
        print("Install torchinfo for model summary: pip install torchinfo")
        print("--- Pose Model ---")
        print(model_pose)
        print("\n--- Classification Model ---")
        print(model_cls)

    # Perform a forward pass
    output_pose = model_pose(dummy_input)
    output_cls = model_cls(dummy_input)

    print(f"\nInput shape: {dummy_input.shape}")
    print(f"Pose output shape: {output_pose.shape}")
    print(f"Classification output shape: {output_cls.shape}")

    assert output_pose.shape == (batch_size, num_pose_outputs)
    assert output_cls.shape == (batch_size, num_class_outputs)

    # Example without specifying out_channels (uses default=6)
    model_default = Inception2DNet(in_channels=input_channels)
    output_default = model_default(dummy_input)
    print(f"\nDefault output shape (out_channels not specified): {output_default.shape}")
    assert output_default.shape == (batch_size, 6) # Default value