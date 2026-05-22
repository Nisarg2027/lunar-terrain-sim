import numpy as np
import matplotlib.pyplot as plt

print("Loading high-res .npy file into memory...")
physics_map = np.load('high_res_spherical_data.npy')

# Extract the elevation layer
elevation_matrix = physics_map[:, :, 2]

# DOWNSAMPLING FOR SAFE DISPLAY
# The [::16, ::16] tells NumPy: "Only grab every 16th row and 16th column"
print("Downsampling the image for safe monitor rendering...")
viewable_map = elevation_matrix[::16, ::16]

# Instead of downsampling the whole moon, we grab a 1000x1000 pixel 
# "high definition" square right near the equator
#print("Extracting a high-res patch of the moon...")
#viewable_map = elevation_matrix[5000:6000, 10000:11000]

print("Opening plot window...")

# We plot the downsampled map, but keep the exact same physics boundaries
pi = np.pi
plt.imshow(viewable_map, cmap='gist_earth', extent=[0, 2*pi, pi, 0])

plt.colorbar(label='Elevation (meters)')
plt.title('High-Resolution Lunar Map (Downsampled for Display)')
plt.xlabel('Phi / Longitude (0 to 6.28 radians)')
plt.ylabel('Theta / Colatitude (0 to 3.14 radians)')

plt.show()