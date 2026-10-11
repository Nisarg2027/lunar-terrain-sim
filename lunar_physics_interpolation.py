import numpy as np
import healpy as hp
from mayavi import mlab
from scipy.spatial import ConvexHull

# ==========================================
# CONFIGURATION (DECOUPLED RESOLUTIONS)
# ==========================================
# 1. The Data Resolution (The blocky sensor buckets)
DATA_NSIDE = 256
DATA_NPIX = hp.nside2npix(DATA_NSIDE) 
LMAX = 3 * DATA_NSIDE - 1 

# 2. The Render Resolution (The high-def 3D canvas)
RENDER_NSIDE = 256
RENDER_NPIX = hp.nside2npix(RENDER_NSIDE)

print("--- LUNAR PHYSICS PIPELINE (3D INTERPOLATION) ---")
print(f"Data Resolution:   {DATA_NPIX:,} pixels")
print(f"Canvas Resolution: {RENDER_NPIX:,} pixels\n")

# ==========================================
# STEP 1: LOAD RAW ISOLATITUDE DATA
# ==========================================
print("STEP 1: Loading high-res spherical grid data...")

try:
    physics_map = np.load('high_res_spherical_data.npy')
    # Downsampling to ::2 to balance the memory load
    theta_matrix = physics_map[::1, ::1, 0]
    phi_matrix = physics_map[::1, ::1, 1]
    elevation_matrix = physics_map[::1, ::1, 2]*1000
except FileNotFoundError:
    print("  [!] .npy not found. Exiting pipeline.")
    exit()

raw_theta = theta_matrix.flatten()
raw_phi = phi_matrix.flatten()
raw_elevation = elevation_matrix.flatten()
	
# ==========================================
# STEP 3: BIN INTO HEALPIX (LOW-RES DATA)
# ==========================================
print("STEP 3: Binning data into blocky HEALPix array...")

pixel_indices = hp.ang2pix(DATA_NSIDE, raw_theta, raw_phi)
sum_elev = np.bincount(pixel_indices, weights=raw_elevation, minlength=DATA_NPIX)
count_elev = np.bincount(pixel_indices, minlength=DATA_NPIX)

dirty_map = np.zeros(DATA_NPIX)
valid_pixels = count_elev > 0
dirty_map[valid_pixels] = sum_elev[valid_pixels] / count_elev[valid_pixels]

mean_elevation = np.mean(dirty_map[valid_pixels])
math_ready_map = np.copy(dirty_map)
math_ready_map[~valid_pixels] = mean_elevation

print("-> Binning complete.\n")

# ==========================================
# STEP 4: SPHERICAL HARMONICS (THE INTERPOLATION)
# ==========================================
print("STEP 4: Executing Spherical Harmonic Interpolation...")

# 1. Extract the pure waves from the blocky DATA_NSIDE map
clean_alm = hp.map2alm(math_ready_map, lmax=LMAX, iter=3)

# 2. THE MAGIC STEP: Bake the waves onto the massive RENDER_NSIDE canvas.
# This forces the math to guess the millions of smooth points between the blocks.
interpolated_lunar_map = hp.alm2map(clean_alm, RENDER_NSIDE, lmax=LMAX)

print("-> 3D Interpolation complete.\n")

# ==========================================
# STEP 5: 3D MAYAVI RENDERING
# ==========================================
print("STEP 5: Launching Mayavi 3D Engine...")

# Get the exact X, Y, Z for the HIGH-RES canvas
theta_centers, phi_centers = hp.pix2ang(RENDER_NSIDE, np.arange(RENDER_NPIX))

# Calculate exaggerated radii for visual effect
terrain_bumps = interpolated_lunar_map - np.min(interpolated_lunar_map)
exaggeration_factor = 2
moon_radius_meters = 1727400
r = moon_radius_meters + (terrain_bumps * exaggeration_factor)

# Convert to actual 3D Cartesian coordinates
x = r * np.sin(theta_centers) * np.cos(phi_centers)
y = r * np.sin(theta_centers) * np.sin(phi_centers)
z = r * np.cos(theta_centers)

# Calculate the ConvexHull on the HIGH-RES PERFECT unit sphere
x_base = np.sin(theta_centers) * np.cos(phi_centers)
y_base = np.sin(theta_centers) * np.sin(phi_centers)
z_base = np.cos(theta_centers)
base_pts = np.column_stack((x_base, y_base, z_base))

print("-> Shrink-wrapping high-resolution mesh network...")
hull = ConvexHull(base_pts)

mlab.figure(size=(900, 900), bgcolor=(0.05, 0.05, 0.05), fgcolor=(1, 1, 1))

# Layer 1: Render the solid, perfectly smooth interpolated surface
mesh = mlab.triangular_mesh(
    x, y, z, 
    hull.simplices, 
    scalars=interpolated_lunar_map, 
    colormap='gray'
)

# Layer 2: Draw the Polar Axis
axis_length = moon_radius_meters + 500000 
mlab.plot3d([0, 0], [0, 0], [-axis_length, axis_length], color=(1.0, 0.0, 0.0), tube_radius=15000)

mlab.colorbar(title='Elevation (meters)', orientation='vertical')
mlab.title('3D Interpolated Lunar Topography (From N=16)', size=0.3)

mlab.show()