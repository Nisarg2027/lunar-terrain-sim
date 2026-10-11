import numpy as np
import healpy as hp
from mayavi import mlab
from scipy.spatial import ConvexHull
from PIL import Image

print("--- STARTING 3D BATCH ROTATION ANIMATION ENGINE ---")

# ==========================================
# 1. FIXED RENDERING GEOMETRY (DONE ONCE)
# ==========================================
RENDER_NSIDE = 256
RENDER_NPIX = hp.nside2npix(RENDER_NSIDE)
moon_radius_meters = 1727400
exaggeration_factor = 2  # Increased to 2x so you can clearly see the 3D terrain blocks!

print("-> Pre-computing static 3D spherical geometry topology...")
theta_centers, phi_centers = hp.pix2ang(RENDER_NSIDE, np.arange(RENDER_NPIX))

# Calculate the structural mesh triangles on a perfect unit sphere
x_base = np.sin(theta_centers) * np.cos(phi_centers)
y_base = np.sin(theta_centers) * np.sin(phi_centers)
z_base = np.cos(theta_centers)
base_pts = np.column_stack((x_base, y_base, z_base))
hull = ConvexHull(base_pts)

# ==========================================
# 2. OPTIMIZED MEMORY-MAPPED DATA STREAM
# ==========================================
print("-> Streaming full NASA dataset from disk...")
try:
    physics_map = np.load('high_res_spherical_data.npy', mmap_mode='r')
except FileNotFoundError:
    print("[!] Error: high_res_spherical_data.npy missing.")
    exit()

# Zero downsampling: Stream every point sequentially in two memory-safe blocks
num_rows = physics_map.shape[0]
midpoint = 1440
sum_h = np.zeros(RENDER_NPIX, dtype=np.float64)
cnt_h = np.zeros(RENDER_NPIX, dtype=np.int64)

slices = [
    (slice(midpoint, num_rows)),
    (slice(0, midpoint))
]

for row_slice in slices:
    chunk_theta = physics_map[row_slice, ::1, 0].flatten()
    chunk_phi   = physics_map[row_slice, ::1, 1].flatten()
    chunk_elev  = physics_map[row_slice, ::1, 2].flatten() * 1000.0
    
    pix_idx = hp.ang2pix(RENDER_NSIDE, chunk_theta, chunk_phi)
    sum_h += np.bincount(pix_idx, weights=chunk_elev, minlength=RENDER_NPIX)
    cnt_h += np.bincount(pix_idx, minlength=RENDER_NPIX)

real_map = np.zeros(RENDER_NPIX)
valid_pixels = cnt_h > 0
real_map[valid_pixels] = sum_h[valid_pixels] / cnt_h[valid_pixels]
real_map[~valid_pixels] = np.mean(real_map[valid_pixels])

# Global scale sync
min_c = np.min(real_map)
max_c = np.max(real_map)

# Clean up temporary accumulation arrays to maximize RAM headroom
del sum_h, cnt_h

# ==========================================
# 3. BATCH GENERATION LOOP (N = 1 TO 256)
# ==========================================
n_values = [1, 2, 4, 8, 16, 32, 64, 128, 256]

for n in n_values:
    print(f"\n---> PROCESSING RESOLUTION SCALE: N = {n}")
    
    # Generate the base low-res block data
    healpix_map_low = hp.ud_grade(real_map, n)
    
    # Mode A: Blocky (Nearest-neighbor mapping back onto high-res canvas)
    blocky_map_high = hp.ud_grade(healpix_map_low, RENDER_NSIDE)
    
    # Mode B: Interpolated (Spherical Harmonic smooth extraction)
    max_l = 3 * n - 1
    waves = hp.map2alm(healpix_map_low, lmax=max_l)
    smooth_map_high = hp.alm2map(waves, nside=RENDER_NSIDE, lmax=max_l)
    
    # Pair configurations together to share rendering pipeline logic smoothly
    render_modes = [
        ("healpix", blocky_map_high),
        ("interpolated", smooth_map_high)
    ]
    
    for suffix, target_dataset in render_modes:
        print(f"  - Synthesizing 3D vertices for 'n={n}_{suffix}'...")
        
        # Displace vertices radially based on dataset heights
        terrain_bumps = target_dataset - min_c
        r = moon_radius_meters + (terrain_bumps * exaggeration_factor)
        
        x = r * x_base
        y = r * y_base
        z = r * z_base
        
        # Initialize canvas and assemble mesh
        fig = mlab.figure(size=(800, 800), bgcolor=(0.02, 0.02, 0.02))
        mesh = mlab.triangular_mesh(x, y, z, hull.simplices, scalars=target_dataset, colormap='gray')
        
        # Draw red polar rotation axis marker
        axis_len = moon_radius_meters + 500000
        mlab.plot3d([0, 0], [0, 0], [-axis_len, axis_len], color=(1.0, 0.0, 0.0), tube_radius=15000)
        
        # --- THE ROTATION CAPTURE ---
        print(f"  - Rotating camera and filming frames for n={n}_{suffix}.gif...")
        frames = []
        
        # FIXED: Turn the camera by 3 degrees (Generates 120 frames)
        for azimuth_angle in range(0, 360, 3):
            
            mlab.view(azimuth=azimuth_angle, elevation=90, distance=axis_len * 4.0)
            
            # Force the graphics engine to redraw the frame
            fig.scene.render() 
            
            # Capture the background rendering buffer into system memory
            screenshot = mlab.screenshot(mode='rgb', antialiased=True)
            frames.append(Image.fromarray(screenshot))
            
        # Compile all frame arrays cleanly into an endless looping GIF
        output_filename = f"n={n}_{suffix}.gif"
        frames[0].save(
            output_filename,
            save_all=True,
            append_images=frames[1:],
            duration=33,  # FIXED: 33ms per frame roughly equals 30 FPS video
            loop=0        
        )
        
        # Completely close figure from background engine memory
        mlab.close(fig)
        print(f"    [Saved] -> {output_filename}")

print("\n--- ALL 3D ROTATION ANIMATIONS COMPILED SUCCESSFULLY ---")