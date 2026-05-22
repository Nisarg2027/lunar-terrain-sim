import numpy as np
from mayavi import mlab

print("Loading high-res spherical data...")
physics_map = np.load('high_res_spherical_data.npy')

# 1. Let's render more detail. Change ::16 to ::8. 
# (If your computer lags, change it back to 16, or try 12)
print("Downsampling for 3D graphics engine...")
theta_matrix = physics_map[::8, ::8, 0]
phi_matrix = physics_map[::8, ::8, 1]
elevation_matrix = physics_map[::8, ::8, 2]

# 2. Isolate the exact height of the terrain
# By subtracting the lowest possible point, we force the deepest crater to sit at 0,
# ensuring all mountains physically extrude outward.
terrain_bumps = elevation_matrix - np.min(elevation_matrix)

# 3. Crank the Exaggeration Factor!
# 20 wasn't enough. We are multiplying the mountain heights by 150.
exaggeration_factor = 150 
moon_radius_meters = 1737400 

# Apply the massive bumps to the base radius
r = moon_radius_meters + (terrain_bumps * exaggeration_factor)

print("Calculating 3D Cartesian coordinates (X, Y, Z)...")
x = r * np.sin(theta_matrix) * np.cos(phi_matrix)
y = r * np.sin(theta_matrix) * np.sin(phi_matrix)
z = r * np.cos(theta_matrix)

print("Launching Mayavi 3D window...")

mlab.figure(size=(900, 900), bgcolor=(0.05, 0.05, 0.05), fgcolor=(1, 1, 1))

# Render the mesh. 
mesh = mlab.mesh(x, y, z, scalars=elevation_matrix, colormap='gray')

mlab.colorbar(title='Elevation (meters)', orientation='vertical')
mlab.title('3D Topographical Lunar Model (Depth Exaggerated)', size=0.3)

mlab.show()