import numpy as np
from scipy.optimize import curve_fit
import matplotlib.pyplot as plt
import os
from scipy.ndimage import gaussian_filter1d

# Path to the directory containing the OCT volumes
data_folder = "/home/medcvr/nirmal/Raising Gripper - June 12/raising_gripper"

# List all .npy files in the directory
volume_files = sorted([f for f in os.listdir(data_folder) if f.startswith("gripper_preview_") and f.endswith(".npy")])

print(volume_files)
# Initialize a list to store depth profiles from each volume
height_profiles = []

# Load each volume, calculate its height profile, and store it
for file in volume_files:
    file_path = os.path.join(data_folder, file)
    volume = np.load(file_path)  # Load the volume from file
    volume = np.squeeze(volume)   # Remove the single channel dimension (shape now becomes (28, 1936, 1152))
    
    # Calculate average intensity across B-scans (axis 0) and width (axis 1) for each height layer
    height_profile = np.mean(volume, axis=(0, 1))  # Normalize to [0, 1] range
    height_profiles.append(height_profile)

# Step 2: Calculate an averaged height profile across all volumes
avg_height_profile = np.mean(height_profiles, axis=0)  / 255

# Define the ranges to interpolate
ranges = [
    (1, 276),
    (493, 660),
    (1014, 1150)
]

# Function to apply linear interpolation within specified ranges
def linear_interpolate_ranges(arr, ranges):
    arr_copy = arr.copy()  # Make a copy to avoid modifying the original array
    
    for start, end in ranges:
        # Get the value before the range and after the range
        start_value = arr_copy[start - 1]
        end_value = arr_copy[end + 1]
        
        # Create interpolated values for the range
        interpolated_values = np.linspace(start_value, end_value, end - start + 1)
        
        # Replace the range in the array with interpolated values
        arr_copy[start:end + 1] = interpolated_values
        
    return arr_copy

# Remove elements from index 1 to 276, 493 to 660, and 1014 to 1150
avg_height_profile = linear_interpolate_ranges(avg_height_profile, ranges)

# Print the updated array
print(avg_height_profile)

# Step 3: Apply Smoothing
# Option 1: Moving Average Smoothing
window_size = 30  # Adjust the window size for different levels of smoothing
smoothed_profile_moving_avg = np.convolve(avg_height_profile, np.ones(window_size)/window_size, mode='same')

# Option 2: Gaussian Smoothing
sigma = 100  # Standard deviation for Gaussian kernel; higher values result in more smoothing
smoothed_profile_gaussian = gaussian_filter1d(avg_height_profile, sigma=sigma)

# Step 4: Visualize the original and smoothed profiles
height_axis = np.arange(avg_height_profile.shape[0])  # This should be 1152, the number of height layers
plt.figure(figsize=(10, 6))
plt.plot(height_axis, avg_height_profile, label="Original Height Profile", alpha=0.5)
plt.plot(height_axis, smoothed_profile_moving_avg, label="Smoothed (Moving Average)", linestyle="--")
plt.plot(height_axis, smoothed_profile_gaussian, label="Smoothed (Gaussian)", linestyle="--")
plt.xlabel("Height (Depth Layer)")
plt.ylabel("Intensity")
plt.title("Height Profile Smoothing")
plt.legend()
plt.show()

# Step 5: Fit an exponential decay function to the smoothed profile (choose one of the smoothed profiles)
def exponential_decay(h, I0, alpha):
    return I0 * np.exp(-alpha * h)

# Perform the fitting using the smoothed profile (Gaussian in this example)
params, _ = curve_fit(exponential_decay, height_axis, avg_height_profile, p0=(avg_height_profile[0], 0.01))
I0, alpha = params
print(f"Fitted parameters: I0 = {I0}, alpha = {alpha}")

# Visualize the fitted curve against the smoothed data
fitted_profile = exponential_decay(height_axis, I0, alpha)
plt.figure(figsize=(10, 6))
plt.plot(height_axis, avg_height_profile, label="Smoothed Height Profile (Moving AVG)")
plt.plot(height_axis, fitted_profile, label="Fitted Exponential Decay", linestyle="--")
plt.xlabel("Height (Depth Layer)")
plt.ylabel("Intensity")
plt.title("Fitted Depthwise Signal Attenuation across Height")
plt.legend()
plt.show()
