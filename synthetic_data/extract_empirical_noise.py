import numpy as np
import matplotlib.pyplot as plt
from numpy.fft import fftn, ifftn, fftshift, ifftshift
from scipy.ndimage import gaussian_filter
import napari


# Replace these lines with actual image loading (e.g., using imageio, OpenCV, etc.)
data_folder = "E:\\pose-estimation\\data\\June 19\\other_objects+occlusion+out_of_view\\2_preview.npy"
volume = np.load(data_folder)  # Load the volume from file
volume = np.squeeze(volume)   # Remove the single channel dimension (shape now becomes (28, 1936, 1152))
print(volume.dtype)

# The following b-scans had only noise in the above volume
bscans = volume[21:25, :, :].transpose((0,2,1))
print(bscans.max())
print(bscans.min())

# Horizontally stack the B-scans side by side
stitched_bscans = np.hstack(bscans)

# Remove black pixel columns (columns where all pixels are 0) which for some reason exists at the end of each B-scan
non_black_columns = np.any(stitched_bscans != 0, axis=0)  # Find columns with any non-zero pixels
stitched_bscans_cleaned = stitched_bscans[:, non_black_columns]  # Keep only non-black columns

np.save('E:\\Github\\pose\\utils\\empirical_noise.npy', stitched_bscans_cleaned)

print("Stitched B-scans shape:", stitched_bscans_cleaned.shape)
# Create an empty 3D array with shape (28, 1936, 1152)
new_oct_volume = np.zeros((28, 1936, 1152))

# Get the number of A-scans in stitched_bscans_cleaned
num_A_scans = stitched_bscans_cleaned.shape[1]

# Step 1: For each B-scan (28 B-scans), randomly select an A-scan from stitched_bscans_cleaned
for i in range(28):
    # For each of the 1152 A-scans, randomly select one A-scan from stitched_bscans_cleaned
    for j in range(1936):
        random_A_scan_index = np.random.randint(num_A_scans)  # Randomly select an A-scan index
        new_oct_volume[i, j, :] = stitched_bscans_cleaned[:, random_A_scan_index]  # Assign the selected A-scan

new_oct_volume = new_oct_volume.astype(np.uint8)
print(new_oct_volume.max())
print(new_oct_volume.min())
# normalize new_oct_volume from 0 to 1
new_oct_volume = (new_oct_volume - new_oct_volume.min()) / (new_oct_volume.max() - new_oct_volume.min())

# Display the stitched B-scans
plt.imshow(stitched_bscans_cleaned, cmap='gray')
plt.axis('off')  # Turn off the axis labels
plt.show()

directory = "E:\\Github\\pose\\CAD\\STLs Raw\\"
synthetic_oct_image = np.load(directory+"0.npy")
print(synthetic_oct_image.dtype)
print(synthetic_oct_image.max())
print(synthetic_oct_image.min())
# Compute the element-wise maximum
synthetic_oct_image = np.maximum(new_oct_volume[::,::8,::8], synthetic_oct_image[::,::8,::8])
#

# Initialize the Napari viewer
viewer = napari.Viewer()
# #
# Add the 3D volume layer
layer = viewer.add_image(synthetic_oct_image, name='Synthetic', scale=(15.876 * 40, 13.481*8, 9.375*8), rgb=False)
layer = viewer.add_image(volume, name='Real', scale=(15.876 * 40, 13.481, 9.375), rgb=False)

layer.rendering = 'attenuated_mip'
layer.colormap = 'gray'
layer.depiction = 'volume'
layer.blending = 'additive'
layer.interpolation3d = 'nearest'
viewer.dims.ndisplay = 3


# Start the Napari viewer
napari.run()