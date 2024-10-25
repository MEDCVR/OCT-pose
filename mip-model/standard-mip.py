import numpy as np
import matplotlib.pyplot as plt
from scipy.ndimage import zoom
from PIL import Image


# Resize function to make all images the same size (e.g., 224x224)
def resize_image(image, new_shape=(224, 224)):
    zoom_factors = (new_shape[0] / image.shape[0], new_shape[1] / image.shape[1])
    resized_image = zoom(image, zoom_factors)
    return resized_image


# Load the volume (assuming you have already loaded it)
volume = np.load("set1_1_artprev.npy")
volume = volume[0]  # Remove the batch/channel dimension
volume = np.transpose(volume, (0, 2, 1))
volume = np.flip(volume, axis=1)  # Flip along the height axis so gripper turns upside
# Now the shape of the volume is (28, 1152, 1936)

# Generate MIP images from different views
# Top view MIP (XY plane, projection along Z-axis)
mip_top_view = np.max(volume, axis=0)  # Shape will be (1152, 1936)

# Side view MIP (YZ plane, projection along X-axis)
mip_side_view = np.max(volume, axis=1)  # Shape will be (28, 1936)

# Front view MIP (XZ plane, projection along Y-axis)
mip_front_view = np.max(volume, axis=2)  # Shape will be (28, 1152)

# Resize MIP images to 224x224
mip_top_view_resized = resize_image(mip_top_view, new_shape=(224, 224))
mip_side_view_resized = resize_image(mip_side_view, new_shape=(224, 224))
mip_front_view_resized = resize_image(mip_front_view, new_shape=(224, 224))

# Add channel dimension to make them (224, 224, 1)
mip_top_view_resized = mip_top_view_resized[..., np.newaxis]
mip_side_view_resized = mip_side_view_resized[..., np.newaxis]
mip_front_view_resized = mip_front_view_resized[..., np.newaxis]

# Function to save a grayscale image as PNG
def save_mip_image(mip_image, filename):
    image_to_save = mip_image.squeeze()  # Remove channel dimension for saving
    img = Image.fromarray((image_to_save * 255).astype(np.uint8))  # Convert to 8-bit grayscale
    img.save(filename)

# Save individual MIP images as grayscale PNGs
save_mip_image(mip_top_view_resized, 'mip_top_view_resized.png')
save_mip_image(mip_side_view_resized, 'mip_side_view_resized.png')
save_mip_image(mip_front_view_resized, 'mip_front_view_resized.png')

# Stack the MIP images into 3 channels (top, side, front) to make a (224, 224, 3) image
mip_combined = np.stack([mip_top_view_resized.squeeze(),
                         mip_side_view_resized.squeeze(),
                         mip_front_view_resized.squeeze()], axis=-1)

# Save the stacked MIP image as a 3-channel PNG (similar to RGB but with grayscale data)
mip_combined_image = Image.fromarray((mip_combined * 255).astype(np.uint8))
mip_combined_image.save('mip_combined_resized.png')

# Optionally, display the resized and stacked images
plt.figure(figsize=(12, 4))
plt.subplot(1, 3, 1)
plt.imshow(mip_top_view_resized.squeeze(), cmap='gray')
plt.title('Top View (XY)')
plt.axis('off')

plt.subplot(1, 3, 2)
plt.imshow(mip_side_view_resized.squeeze(), cmap='gray')
plt.title('Side View (YZ)')
plt.axis('off')

plt.subplot(1, 3, 3)
plt.imshow(mip_front_view_resized.squeeze(), cmap='gray')
plt.title('Front View (XZ)')
plt.axis('off')

plt.show()