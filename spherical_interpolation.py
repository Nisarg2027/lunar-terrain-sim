import numpy as np
import healpy as hp
from mayavi import mlab
from scipy.spatial import ConvexHull

print("--- 3D HEALPIX ISOLATED INTERPOLATION TEST ---")

# ==========================================
# 1. SETUP BASE SPHERE (12 PIXELS)
# ==========================================
NSIDE = 1
NPIX = hp.nside2npix(NSIDE)
lunar_map = np.arange(NPIX, dtype=float) * 100.0
r_base = 1737400 # Radius of moon

# ==========================================
# 2. SELECT RANDOM TARGET
# ==========================================
target_pixel = np.random.randint(0, NPIX)
found = False
while not found:
    test_theta = np.arccos(2 * np.random.rand() - 1)
    test_phi = np.random.rand() * 2 * np.pi
    if hp.ang2pix(NSIDE, test_theta, test_phi) == target_pixel:
        robot_theta = test_theta
        robot_phi = test_phi
        found = True

# Run interpolation math
interpolated_elevation = hp.get_interp_val(lunar_map, robot_theta, robot_phi)

# ==========================================
# 3. MAYAVI 3D RENDERING
# ==========================================
print("-> Launching Visualization...")
mlab.figure(size=(800, 800), bgcolor=(0.05, 0.05, 0.05), fgcolor=(1, 1, 1))

# --- A. Render the 12 Base HEALPix Pixels ---
# To draw the sphere smoothly in Mayavi, we sample it at a higher resolution
# but paint it using the 12-pixel map data.
high_res_nside = 32
high_res_npix = hp.nside2npix(high_res_nside)
theta_high, phi_high = hp.pix2ang(high_res_nside, np.arange(high_res_npix))

# Find which of the 12 base pixels every high-res point belongs to
base_pixel_mapping = hp.ang2pix(NSIDE, theta_high, phi_high)
painted_scalars = lunar_map[base_pixel_mapping]

x = r_base * np.sin(theta_high) * np.cos(phi_high)
y = r_base * np.sin(theta_high) * np.sin(phi_high)
z = r_base * np.cos(theta_high)

hull = ConvexHull(np.column_stack((x, y, z)))

mlab.triangular_mesh(
    x, y, z, 
    hull.simplices, 
    scalars=painted_scalars, 
    colormap='Set3', # Distinct colors for the 12 pixels
    opacity=0.8
)

# --- B. Render the 12 Mathematical Centers ---
# These are the actual coordinate points the formula uses!
theta_centers, phi_centers = hp.pix2ang(NSIDE, np.arange(NPIX))
cx = r_base * 1.05 * np.sin(theta_centers) * np.cos(phi_centers)
cy = r_base * 1.05 * np.sin(theta_centers) * np.sin(phi_centers)
cz = r_base * 1.05 * np.cos(theta_centers)

mlab.points3d(cx, cy, cz, scale_factor=150000, color=(0, 1, 0), resolution=20) # Green Orbs

# --- C. Render the Random Robot Location ---
rx = r_base * 1.05 * np.sin(robot_theta) * np.cos(robot_phi)
ry = r_base * 1.05 * np.sin(robot_theta) * np.sin(robot_phi)
rz = r_base * 1.05 * np.cos(robot_theta)

mlab.points3d(rx, ry, rz, scale_factor=200000, color=(1, 0, 0), resolution=20) # Red Orb

mlab.title(f'Robot Elev: {interpolated_elevation:.1f}m | Base Elev: {lunar_map[target_pixel]:.1f}m', size=0.3)
mlab.show()