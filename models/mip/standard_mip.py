import torch
import torch.nn as nn
import torch.nn.functional as F
import math # Keep for potential future use, though not strictly needed in current conversion

# --- Helper: Truncated Normal Initialization (Copied directly) ---
def truncated_normal_(tensor, mean=0.0, std=0.01):
    """
    Fills the input Tensor with values drawn from a truncated normal distribution.
    Args:
        tensor: an n-dimensional torch.Tensor
        mean: the mean of the normal distribution
        std: the standard deviation of the normal distribution
    """
    with torch.no_grad():
        size = tensor.shape
        # Generate 4x samples to draw from to approximate truncation
        tmp = tensor.new_empty(size + (4,)).normal_()
        valid = (tmp < 2) & (tmp > -2) # Truncate at +/- 2 std deviations
        ind = valid.max(-1, keepdim=True)[1]
        tensor.data.copy_(tmp.gather(-1, ind).squeeze(-1))
        tensor.data.mul_(std).add_(mean)
        return tensor

# --- Helper: Initial Layer 2D (Converted from 3D version) ---
def initial_layer_2d(in_channels, initial_fm_out=64):
    """
    Creates the initial block similar to the paper's description but in 2D.
    Args:
        in_channels (int): Number of input channels (should be 2 for MIP+Depth).
        initial_fm_out (int): Number of output feature maps after this block.
    """
    return nn.Sequential(
        # ConvBNReLU 1
        nn.Conv2d(in_channels, 48, kernel_size=3, stride=1, padding=1, bias=False),
        nn.BatchNorm2d(48),
        nn.ReLU(inplace=True),
        # ConvBNReLU 2 (with stride 2)
        nn.Conv2d(48, initial_fm_out, kernel_size=3, stride=2, padding=1, bias=False),
        nn.BatchNorm2d(initial_fm_out),
        nn.ReLU(inplace=True),
        # ConvBNReLU 3
        nn.Conv2d(initial_fm_out, initial_fm_out, kernel_size=3, stride=1, padding=1, bias=False),
        nn.BatchNorm2d(initial_fm_out),
        nn.ReLU(inplace=True),
        # ConvBNReLU 4
        nn.Conv2d(initial_fm_out, initial_fm_out, kernel_size=3, stride=1, padding=1, bias=False),
        nn.BatchNorm2d(initial_fm_out),
        nn.ReLU(inplace=True),
        # ConvBNReLU 5
        nn.Conv2d(initial_fm_out, initial_fm_out, kernel_size=3, stride=1, padding=1, bias=False),
        nn.BatchNorm2d(initial_fm_out),
        nn.ReLU(inplace=True)
    )


# --- Inception Block 2D (Converted from 3D version) ---
class InceptionBlock2D(nn.Module):
    def __init__(self, in_channels, inception_dims, stride, scale):
        super(InceptionBlock2D, self).__init__()
        self.scale = scale
        self.stride = stride
        if self.stride not in [1, 2]:
            raise ValueError("Stride must be 1 or 2")
        if len(inception_dims) != 5:
            raise ValueError("inception_dims requires 5 values [p1, p2_1x1, p2_3x3, p3_1x1, p3_3x3]")

        p1_ch, p2_1x1_ch, p2_3x3_ch, p3_1x1_ch, p3_3x3_ch = inception_dims

        # --- Path 1 ---
        self.conv1x1_1 = nn.Sequential(
            nn.Conv2d(in_channels, p1_ch, kernel_size=1, stride=stride, bias=False),
            nn.BatchNorm2d(p1_ch),
            nn.ReLU(inplace=True)
        )

        # --- Path 2 ---
        self.conv1x1_2 = nn.Sequential(
            nn.Conv2d(in_channels, p2_1x1_ch, kernel_size=1, bias=False),
            nn.BatchNorm2d(p2_1x1_ch),
            nn.ReLU(inplace=True)
        )
        self.conv3x3_2 = nn.Sequential(
            nn.Conv2d(p2_1x1_ch, p2_3x3_ch, kernel_size=3, stride=stride, padding=1, bias=False),
            nn.BatchNorm2d(p2_3x3_ch),
            nn.ReLU(inplace=True)
        )

        # --- Path 3 ---
        self.conv1x1_3 = nn.Sequential(
            nn.Conv2d(in_channels, p3_1x1_ch, kernel_size=1, bias=False),
            nn.BatchNorm2d(p3_1x1_ch),
            nn.ReLU(inplace=True)
        )
        self.conv3x3_3_1 = nn.Sequential(
            nn.Conv2d(p3_1x1_ch, p3_3x3_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(p3_3x3_ch),
            nn.ReLU(inplace=True)
        )
        self.conv3x3_3_2 = nn.Sequential(
            nn.Conv2d(p3_3x3_ch, p3_3x3_ch, kernel_size=3, stride=stride, padding=1, bias=False),
            nn.BatchNorm2d(p3_3x3_ch),
            nn.ReLU(inplace=True)
        )

        # --- Shortcut / Adjusted Input Path (Converted from 3D version) ---
        total_output_channels = p1_ch + p2_3x3_ch + p3_3x3_ch
        shortcut_layers = []
        if stride == 2:
            # Complex shortcut for stride=2, translated from 3D code
            shortcut_layers.extend([
                nn.Conv2d(in_channels, in_channels, kernel_size=3, stride=stride, padding=1, bias=False),
                nn.BatchNorm2d(in_channels),
                nn.ReLU(inplace=True),
                nn.Conv2d(in_channels, total_output_channels, kernel_size=1, stride=1, bias=False),
                nn.BatchNorm2d(total_output_channels),
            ])
        elif in_channels != total_output_channels: # Stride=1, but channels need adjusting
            shortcut_layers.extend([
                nn.Conv2d(in_channels, total_output_channels, kernel_size=1, stride=1, bias=False),
                nn.BatchNorm2d(total_output_channels),
            ])
        # If stride=1 and channels match, shortcut_layers remains empty -> Identity
        self.adjusted_input_path = nn.Sequential(*shortcut_layers) if shortcut_layers else nn.Identity()


    def forward(self, x):
        shortcut_x = self.adjusted_input_path(x) # Calculate adjusted input / shortcut

        # Calculate main paths
        out_p1 = self.conv1x1_1(x)
        out_p2 = self.conv3x3_2(self.conv1x1_2(x))
        out_p3 = self.conv3x3_3_2(self.conv3x3_3_1(self.conv1x1_3(x)))

        # Concatenate path outputs
        output = torch.cat([out_p1, out_p2, out_p3], dim=1) # dim=1 for channels (N, C, H, W)

        # Add residual (scaled output + shortcut)
        output = self.scale * output + shortcut_x
        output = F.relu(output) # Final ReLU after addition

        return output

# --- Inception Module 2D (Converted from 3D version) ---
class InceptionModule2D(nn.Module):
    def __init__(self, in_channels, num_inception_blocks, inception_dims, inception_block_scale, module_scale):
        super(InceptionModule2D, self).__init__()
        self.residual_scale = module_scale

        self.layers = nn.ModuleList()

        # First block is always reduction (stride=2)
        self.layers.append(InceptionBlock2D(
            in_channels=in_channels,
            inception_dims=inception_dims,
            stride=2,
            scale=inception_block_scale
        ))

        # Output channels after the first reduction block
        current_out_channels = inception_dims[0] + inception_dims[2] + inception_dims[4]

        # Subsequent blocks are normal (stride=1)
        # num_inception_blocks refers to the count of these stride=1 blocks
        for _ in range(num_inception_blocks):
            self.layers.append(InceptionBlock2D(
                in_channels=current_out_channels, # Input to normal block is output of previous
                inception_dims=inception_dims,    # Use same dims for normal blocks within the module
                stride=1,
                scale=inception_block_scale
            ))
            # Output channels don't change for stride=1 blocks in this specific design's residual path

        # --- Residual connection across the module (Converted from 3D version) ---
        self.residual_path = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(in_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels, current_out_channels, kernel_size=1, stride=1, bias=False),
            nn.BatchNorm2d(current_out_channels),
        )

    def forward(self, x):
        residual = self.residual_path(x) # Calculate the cross-module residual

        # Pass input through the inception blocks sequentially
        module_output = x
        for layer in self.layers:
            module_output = layer(module_output)

        # Add the cross-module residual (scaled main path + residual)
        # Applying scale to module_output based on original code's structure
        return module_output * self.residual_scale + residual


# --- Main Inception 2D Network (Converted from 3D version) ---
class Inception2D(nn.Module):
    """
    PyTorch implementation of the 2D Inception network based on Gessert et al. (2018).
    Adapted for 2 input channels (MIP + Depth Index).
    Uses kwargs for configuration.
    """
    def __init__(self, **kwargs):
        super(Inception2D, self).__init__()

        # --- Configuration Extraction ---
        in_channels = kwargs.get('in_channels', 2) # Default to 2 channels
        if 'out_channels' not in kwargs:
             raise ValueError("Missing required keyword argument 'out_channels'")
        out_num = kwargs['out_channels']

        if 'inception_config' not in kwargs:
             raise ValueError("Missing required keyword argument 'inception_config'")
        config = kwargs['inception_config'] # Expects an object with config attributes

        # --- Network Layers ---
        self.layers = nn.ModuleList()

        # 1. Initial Block (2D)
        initial_fm = 64 # Output channels of the initial block
        self.layers.append(initial_layer_2d(in_channels, initial_fm_out=initial_fm))
        current_channels = initial_fm

        # 2. Inception Modules (2D)
        for i in range(len(config.num_inception_blocks)):
            module_in_channels = current_channels
            self.layers.append(InceptionModule2D(
                in_channels=module_in_channels,
                num_inception_blocks=config.num_inception_blocks[i],
                inception_dims=config.inception_dims[i], # Pass the list/tuple of 5 dims
                inception_block_scale=config.inception_block_scale,
                module_scale=config.module_scale
            ))
            # Update current_channels for the *next* module's input
            # The output channels of a module is determined by its last block's output
            # which is the total output channels of the last InceptionBlock2D
            current_channels = config.inception_dims[i][0] + config.inception_dims[i][2] + config.inception_dims[i][4]

        # 3. Global Pooling (2D)
        self.global_pool = nn.AdaptiveAvgPool2d(1) # Use 2D pooling

        # 4. Fully Connected Layer
        fc_in_features = current_channels # Input features from the last module output
        self.fc = nn.Linear(fc_in_features, out_num)

        # 5. Initialize Weights
        self._initialize_weights()

    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        x = self.global_pool(x)
        x = torch.flatten(x, 1) # Flatten the output for the FC layer
        x = self.fc(x)
        return x

    def _initialize_weights(self):
        """Applies truncated normal initialization to Conv2d and Linear layers."""
        for m in self.modules():
            if isinstance(m, nn.Conv2d): # Check for Conv2d
                truncated_normal_(m.weight, std=0.01)
                if m.bias is not None: # Should generally be False based on code
                     nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d): # Check for BatchNorm2d
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                truncated_normal_(m.weight, std=0.01)
                nn.init.constant_(m.bias, 0)


# --- Example Configuration Class (MUST BE POPULATED ACCURATELY) ---
class InceptionConfig:
    """ Class to hold configuration parameters for the Inception network. """
    def __init__(self):
        # **IMPORTANT**: These values MUST be set based on the paper's Figure 7 / Table 1
        # The structure follows the 3D code logic where `inception_dims` is used for
        # both the reduction and normal blocks within a module.
        # Format: [p1_ch, p2_1x1, p2_3x3, p3_1x1, p3_3x3]

        # Dimensions for Module 1 (Used for 1 reduction block + num_inception_blocks[0] normal blocks)
        mod1_dims = [64, 64, 30, 64, 30] # EXAMPLE - From Table 1, Row 1 (Reduction /2) - VERIFY THIS MAPPING

        # Dimensions for Module 2 (Used for 1 reduction block + num_inception_blocks[1] normal blocks)
        mod2_dims = [86, 86, 40, 86, 40] # EXAMPLE - From Table 1, Row 3 (Reduction /2) - VERIFY THIS MAPPING

        # List of dimensions for each module
        self.inception_dims = [mod1_dims, mod2_dims]

        # Number of *normal* (stride=1) blocks per module (following the reduction block)
        self.num_inception_blocks = [3, 4] # Example: Module 1 has 1 reduction + 3 normal, Module 2 has 1 reduction + 4 normal

        # Scales
        self.inception_block_scale = 0.2   # Scale within InceptionBlock's residual path
        self.module_scale = 1.0            # Scale for the cross-module residual path

# --- Example Usage ---
if __name__ == '__main__':
    cfg = InceptionConfig() # Use the config class
    batch_size = 8
    in_channels = 2 # MIP + Depth Index
    h, w = 224, 224
    num_outputs = 6 # Example: 3 position + 3 orientation params

    dummy_input = torch.randn(batch_size, in_channels, h, w)

    # Instantiate the 2D model
    model = Inception2D(
        in_channels=in_channels, # Explicitly pass, though default is 2
        out_channels=num_outputs,
        inception_config=cfg
    )

    print("--- Model Architecture ---")
    # print(model) # Print the model layers

    # Optional: Summary using torchinfo
    try:
        from torchinfo import summary
        print("\n--- Model Summary ---")
        summary(model, input_size=(batch_size, in_channels, h, w), depth=5) # Adjust depth as needed
    except ImportError:
        print("\nInstall torchinfo for detailed summary: pip install torchinfo")

    # Test forward pass
    with torch.no_grad(): # Use no_grad for inference example
        output = model(dummy_input)

    print(f"\nInput Shape: {dummy_input.shape}")
    print(f"Output Shape: {output.shape}")

    assert output.shape == (batch_size, num_outputs)
    print("\nModel forward pass successful with correct output shape.")