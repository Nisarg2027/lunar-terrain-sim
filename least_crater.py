import numpy as np
import healpy as hp
import matplotlib.pyplot as plt

print("--- EQUATORIAL MICRO-SEARCH OPTIMIZATION ---")

# ==========================================
# 1. LOAD HIGH-RES LUNAR TOPOGRAPHY
# ==========================================
print("-> Loading NASA dataset...")
try:
    moon_mmap = np.load('high_res_spherical_data.npy', mmap_mode='r')
except FileNotFoundError:
    print("File missing.")
    exit()

master_N = 1024
total_master_pix = hp.nside2npix(master_N)

t = moon_mmap[::1, ::1, 0].flatten()
p = moon_mmap[::1, ::1, 1].flatten()
h = moon_mmap[::1, ::1, 2].flatten() * 1000.0

print("-> Binning Master HEALPix map...")
pix_idx = hp.ang2pix(master_N, t, p)
sum_h = np.bincount(pix_idx, weights=h, minlength=total_master_pix)
cnt_h = np.bincount(pix_idx, minlength=total_master_pix)

real_map = np.zeros(total_master_pix)
is_good = cnt_h > 0
real_map[is_good] = sum_h[is_good] / cnt_h[is_good]
real_map[~is_good] = np.mean(real_map[is_good])

del moon_mmap, t, p, h, sum_h, cnt_h, pix_idx

# ==========================================
# 2. DEFINE THE NANOROBOT SWARM
# ==========================================
swarm_N = 32
total_robots = hp.nside2npix(swarm_N)
base_theta, base_phi = hp.pix2ang(swarm_N, np.arange(total_robots))

crater_threshold = -1000.0

print(f"\n-> Generating Swarm Grid: {total_robots} Nanorobots (N={swarm_N})")

# Calculate original casualties at exactly (0,0)
original_pixels = hp.ang2pix(master_N, base_theta, base_phi)
original_elevations = real_map[original_pixels]
original_craters = np.sum(original_elevations < crater_threshold)
original_survival = ((total_robots - original_craters) / total_robots) * 100

# ==========================================
# 3. CALCULATE EXACT BUCKET DEVIATION 
# ==========================================
# hp.nside2resol calculates the average angular resolution (distance between pixel centers) in radians
bucket_res_rad = hp.nside2resol(swarm_N)
bucket_res_deg = np.degrees(bucket_res_rad)

# The search space only needs to flicker halfway to the next robot in any direction
deviation = bucket_res_deg / 2.0

lunar_radius_km = 1737.4
bucket_res_km = lunar_radius_km * bucket_res_rad
deviation_km = bucket_res_km / 2.0

print("\n==========================================")
print("SWARM BUCKET MATHEMATICS")
print(f"Bucket Angular Resolution: {bucket_res_deg:.3f}°")
print(f"Bucket Physical Width:     {bucket_res_km:.3f} km")
print(f"Max Required Deviation:    +/- {deviation:.3f}° (+/- {deviation_km:.3f} km)")
print("==========================================\n")

# ==========================================
# 4. TARGETED MICRO-SEARCH AT (0,0)
# ==========================================
target_lon = 0.0
target_lat = 0.0

min_lon = target_lon - deviation
max_lon = target_lon + deviation
min_lat = target_lat - deviation
max_lat = target_lat + deviation

print(f"-> Commencing Micro-Search (Flickering around Lon 0°, Lat 0°)...")
print(f"   Longitude Range: [{min_lon:.3f}°, {max_lon:.3f}°]")
print(f"   Latitude Range:  [{min_lat:.3f}°, {max_lat:.3f}°]")

# Create a highly refined sub-degree grid strictly inside this specific bucket boundary
fine_lons = np.linspace(min_lon, max_lon, 100)
fine_lats = np.linspace(min_lat, max_lat, 100)

fewest_craters = original_craters 
best_axis = (target_lon, target_lat)
best_theta = base_theta
best_phi = base_phi
best_elevations = original_elevations

micro_searches = len(fine_lons) * len(fine_lats)
m_search = 0

for lon in fine_lons:
    for lat in fine_lats:
        m_search += 1
        
        r = hp.Rotator(rot=(lon, lat, 0), deg=True)
        rot_theta, rot_phi = r(base_theta, base_phi)
        
        landing_pixels = hp.ang2pix(master_N, rot_theta, rot_phi)
        robot_elevations = real_map[landing_pixels]
        crater_hits = np.sum(robot_elevations < crater_threshold)
        
        if crater_hits < fewest_craters:
            fewest_craters = crater_hits
            best_axis = (lon, lat)
            best_theta = rot_theta
            best_phi = rot_phi
            best_elevations = robot_elevations
        if(m_search%500==0): print(f"$ {m_search} /$ {micro_searches} ")

optimal_survival = ((total_robots - fewest_craters) / total_robots) * 100

print("\n==========================================")
print(f"MICRO-SEARCH COMPLETE")
print(f"Baseline Casualties at (0,0): {original_craters} ({original_survival:.2f}% Survival)")
print(f"Optimal Micro-Tilt Axis: Longitude {best_axis[0]:.3f}°, Latitude {best_axis[1]:.3f}°")
print(f"Optimal Casualties: {fewest_craters} ({optimal_survival:.2f}% Survival)")
print("==========================================")

# ==========================================
# 5. VISUALIZE THE COMPARISON
# ==========================================
print("-> Rendering comparison maps...")

fig = plt.figure(figsize=(18, 8))

# --- MAP 1: ORIGINAL BASELINE (0,0) ---
hp.mollview(
    real_map, 
    sub=(2, 1, 1), 
    title=f"Original Baseline at (0,0) | Survival: {original_survival:.2f}%",
    cmap='gray', 
    min=np.min(real_map), max=np.max(real_map),
    rot=(0, 0, 0),
    fig=fig.number
)

orig_safe_mask = original_elevations >= crater_threshold
orig_crater_mask = original_elevations < crater_threshold

hp.projscatter(base_theta[orig_safe_mask], base_phi[orig_safe_mask], color='green', s=0.1, alpha=0.8, marker='o')
hp.projscatter(base_theta[orig_crater_mask], base_phi[orig_crater_mask], color='red', s=0.1, alpha=1.0, marker='x')


# --- MAP 2: OPTIMAL TILT ---
hp.mollview(
    real_map, 
    sub=(2, 1, 2), 
    title=f"Optimized Micro-Tilt | Survival: {optimal_survival:.2f}% | Lat: {best_axis[1]:.3f}°, Lon: {best_axis[0]:.3f}°",
    cmap='gray', 
    min=np.min(real_map), max=np.max(real_map),
    rot=(0, 0, 0), 
    fig=fig.number
)

opt_safe_mask = best_elevations >= crater_threshold
opt_crater_mask = best_elevations < crater_threshold

hp.projscatter(best_theta[opt_safe_mask], best_phi[opt_safe_mask], color='green', s=0.1, alpha=0.8, marker='o')
hp.projscatter(best_theta[opt_crater_mask], best_phi[opt_crater_mask], color='red', s=0.1, alpha=1.0, marker='x')

plt.tight_layout()
plt.savefig('swarm_micro_optimization_0_0.jpg', dpi=300, bbox_inches='tight')
print("-> Render complete! Check 'swarm_micro_optimization_0_0.jpg'")
plt.show()

