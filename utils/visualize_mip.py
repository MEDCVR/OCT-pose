import numpy as np
import matplotlib
matplotlib.use('TkAgg')
import matplotlib.pyplot as plt

def visualize_channels(npy_file_path, num_channels_to_show=24):
    # Load and inspect data
    data = np.load(npy_file_path)
    print(f"Data shape: {data.shape}")
    print(f"Data type: {data.dtype}")
    print(f"Data range: [{data.min()}, {data.max()}]")
    
    total_channels = data.shape[-1]
    channels_to_show = min(num_channels_to_show, total_channels)
    grid_size = int(np.ceil(np.sqrt(channels_to_show)))
    
    fig, axes = plt.subplots(grid_size, grid_size, figsize=(15, 15))
    fig.suptitle(f'Channel Visualization from {npy_file_path}')
    
    # Make axes 2D if it's 1D
    if grid_size == 1:
        axes = np.array([[axes]])
    elif len(np.array(axes).shape) == 1:
        axes = axes.reshape(1, -1)
    
    for i in range(grid_size * grid_size):
        row = i // grid_size
        col = i % grid_size
        
        if i < channels_to_show:
            channel = data[..., i]
            
            # Normalize if needed
            if channel.max() <= 1.0 and channel.dtype == np.float64:
                channel = (channel * 255).astype(np.uint8)
            
            # Print channel stats
            print(f"Channel {i} range: [{channel.min()}, {channel.max()}]")
            
            # Plot with explicit normalization
            axes[row, col].imshow(channel, cmap='gray', vmin=0, vmax=255)
            axes[row, col].set_title(f'Channel {i}')
        
        axes[row, col].axis('off')
    
    plt.tight_layout()
    plt.show(block=True)

# Test with your file
visualize_channels('/home/medcvr/nirmal/data-mip/July 3/other_object+mirror/1_preview.npy')
visualize_channels('/home/medcvr/nirmal/data-mip/July 3/other_object+mirror/2_preview.npy')