import numpy as np
import healpy as hp
from mayavi import mlab
from scipy.spatial import ConvexHull

# ==========================================
# CONFIGURATION (WIREFRAME SAFE MODE)
# ==========================================
# NSIDE dropped to 128. Drawing wireframes on millions of 
# pixels will overwhelm the RAM. 128 provides a clean, visible grid.
NSIDE = 16
NPIX = hp.nside2npix(NSIDE) 
LMAX = 3 * NSIDE - 1 # Aerospace standard for LMAX

print("--- LUNAR PHYSICS PIPELINE ---")
print(f"Target HEALPix Resolution: {NPIX:,} pixels\n")

# ==========================================
# STEP 1: LOAD RAW ISOLATITUDE DATA
# ==========================================
print("STEP 1: Loading high-res spherical grid data...")

try:
    physics_map = np.load('high_res_spherical_data.npy')
    # Downsampling to ::2 to balance the memory load with the wireframe rendering
    theta_matrix = physics_map[::1, ::1, 0]
    phi_matrix = physics_map[::1, ::1, 1]
    elevation_matrix = physics_map[::1, ::1, 2]
except FileNotFoundError:
    print("  [!] .npy not found. Exiting pipeline.")
    exit()

# Flatten the 2D matrices into 1D point clouds
raw_theta = theta_matrix.flatten()
raw_phi = phi_matrix.flatten()
raw_elevation = elevation_matrix.flatten()
	

# ==========================================
# STEP 3: BIN INTO HEALPIX
# ==========================================
print("STEP 3: Binning data into HEALPix array...")

# Calculate which bucket every point belongs to
pixel_indices = hp.ang2pix(NSIDE, raw_theta, raw_phi)

# Aggregate the data
sum_elev = np.bincount(pixel_indices, weights=raw_elevation, minlength=NPIX)
count_elev = np.bincount(pixel_indices, minlength=NPIX)

dirty_map = np.zeros(NPIX)
valid_pixels = count_elev > 0
dirty_map[valid_pixels] = sum_elev[valid_pixels] / count_elev[valid_pixels]

# Temporarily fill missing data so math doesn't break
mean_elevation = np.mean(dirty_map[valid_pixels])
math_ready_map = np.copy(dirty_map)
math_ready_map[~valid_pixels] = mean_elevation

print("-> Binning complete.\n")

# ==========================================
# STEP 4: SPHERICAL HARMONICS (CLEANUP)
# ==========================================
print("STEP 4: Running Spherical Harmonic Transform...")

# Extract the pure mathematical wave coefficients (The C_lm variables)
clean_alm = hp.map2alm(math_ready_map, lmax=LMAX, iter=3)

# Bake the mathematical waves back into a flawless 1D digital array
perfect_lunar_map = hp.alm2map(clean_alm, NSIDE, lmax=LMAX)

print("-> Physics Synthesis complete. Extracted pure topographical waves.\n")

# ==========================================
# STEP 5: 3D MAYAVI RENDERING
# ==========================================
print("STEP 5: Launching Mayavi 3D Engine...")

# Get the exact X, Y, Z of every HEALPix pixel center
theta_centers, phi_centers = hp.pix2ang(NSIDE, np.arange(NPIX))

# Calculate exaggerated radii for visual effect
terrain_bumps = perfect_lunar_map - np.min(perfect_lunar_map)
exaggeration_factor = 150 
moon_radius_meters = 1737400
r = moon_radius_meters + (terrain_bumps * exaggeration_factor)

# Convert to actual 3D Cartesian coordinates (The Bumpy Moon)
x = r * np.sin(theta_centers) * np.cos(phi_centers)
y = r * np.sin(theta_centers) * np.sin(phi_centers)
z = r * np.cos(theta_centers)

# ENGINEERING TRICK: Triangulation Fix
# Calculate the ConvexHull on a PERFECT unit sphere
x_base = np.sin(theta_centers) * np.cos(phi_centers)
y_base = np.sin(theta_centers) * np.sin(phi_centers)
z_base = np.cos(theta_centers)
base_pts = np.column_stack((x_base, y_base, z_base))

print("-> Calculating spherical mesh network...")
hull = ConvexHull(base_pts)

mlab.figure(size=(900, 900), bgcolor=(0.05, 0.05, 0.05), fgcolor=(1, 1, 1))

# Layer 1: Render the solid, smoothed HEALPix surface
mesh = mlab.triangular_mesh(
    x, y, z, 
    hull.simplices, 
    scalars=perfect_lunar_map, 
    colormap='gray'
)

# Layer 2: Render the geometric HEALPix grid outline on top
grid_lines = mlab.triangular_mesh(
    x, y, z, 
    hull.simplices, 
    representation='wireframe', 
    color=(0.0, 0.8, 1.0),  # Cyan blue for visibility
    line_width=1.0
)

# Layer 3: Draw the Polar Axis
axis_length = moon_radius_meters + 500000 
mlab.plot3d([0, 0], [0, 0], [-axis_length, axis_length], color=(1.0, 0.0, 0.0), tube_radius=15000)

mlab.colorbar(title='Elevation (meters)', orientation='vertical')
mlab.title('Spherical Harmonic Smoothed Lunar Topography', size=0.3)

mlab.show()