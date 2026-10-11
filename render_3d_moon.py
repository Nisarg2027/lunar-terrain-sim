import numpy as np
from mayavi import mlab

print("Loading high-res spherical data...")
physics_map = np.load('high_res_spherical_data.npy')

print("Cropping artificial poles and downsampling for 3D graphics engine...")
# Determine how many rows make up the top/bottom 3% (the fake flat poles)
total_rows = physics_map.shape[0]
pole_crop = int(total_rows * 0.03)

# Extract matrices, crop poles, and use ::4 for high detail
theta_matrix = physics_map[pole_crop:-pole_crop:4, ::4, 0]
phi_matrix = physics_map[pole_crop:-pole_crop:4, ::4, 1]
elevation_matrix = physics_map[pole_crop:-pole_crop:4, ::4, 2]

# Isolate the exact height of the terrain
terrain_bumps = elevation_matrix - np.min(elevation_matrix)

# Exaggeration at 200 provides massive mountains without breaking the geometry
exaggeration_factor = 2000	
moon_radius_meters = 1737400

# Apply the bumps to the base radius
r = moon_radius_meters + (terrain_bumps * exaggeration_factor)

print("Calculating 3D Cartesian coordinates (X, Y, Z)...")
x = r * np.sin(theta_matrix) * np.cos(phi_matrix)
y = r * np.sin(theta_matrix) * np.sin(phi_matrix)
z = r * np.cos(theta_matrix)

print("Launching Mayavi 3D window...")

mlab.figure(size=(900, 900), bgcolor=(0.05, 0.05, 0.05), fgcolor=(1, 1, 1))

# Render the mesh (Adding 'surface' representation stops the GPU from over-smoothing it)
mesh = mlab.mesh(x, y, z, scalars=elevation_matrix, colormap='gray', representation='surface')

# ==========================================
# DRAW THE POLAR AXIS
# ==========================================
# We extend the line 500,000 meters past the actual surface so it sticks out
axis_length = moon_radius_meters + 500000 

# Define the start point (South Pole) and end point (North Pole)
axis_x = [0, 0]
axis_y = [0, 0]
axis_z = [-axis_length, axis_length]

# Draw the axis. 
# We make it bright red (1, 0, 0) and give it a 'tube_radius' of 15,000 meters 
# so it renders as a solid physical cylinder rather than a paper-thin line.
mlab.plot3d(
    axis_x, axis_y, axis_z, 
    color=(1.0, 0.0, 0.0), 
    tube_radius=15000
)

mlab.colorbar(title='Elevation (meters)', orientation='vertical')
mlab.title('3D Topographical Lunar Model (Detail Enhanced + Polar Axis)', size=0.3)

mlab.show()