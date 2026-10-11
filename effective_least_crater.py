import numpy as np
import healpy as hp
import matplotlib.pyplot as plt

print("--- EQUATORIAL MICRO-SEARCH (EXACT ROBOT-TO-SUN RAY-TRACING) ---")

# ==========================================
# 0. SOLAR POSITION INPUT
# ==========================================
print("\n--- SOLAR POSITION INPUT ---")
sun_lon_deg = float(input("Enter Sun Longitude (e.g. 45.0): "))
sun_lat_deg = float(input("Enter Sun Latitude (e.g. 10.0): "))

# ==========================================
# 1. LOAD HIGH-RES LUNAR TOPOGRAPHY
# ==========================================
print("\n-> Loading NASA dataset...")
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
swarm_N = 16
total_robots = hp.nside2npix(swarm_N)
base_theta, base_phi = hp.pix2ang(swarm_N, np.arange(total_robots))

# Define what elevation mathematically constitutes a "Crater"
crater_threshold = 0.0 

print(f"\n-> Generating Global Swarm Grid: {total_robots} Nanorobots (N={swarm_N})")

# ==========================================
# 2.5 EXACT ROBOT-TO-SUN RAY-MARCHING
# ==========================================
print(f"-> Generating True Spherical Shadow Map (Sun at Lon {sun_lon_deg}°, Lat {sun_lat_deg}°)...")

# 1. Get 3D vectors for ALL 12 Million pixels on the Master Map
lons, lats = hp.pix2ang(master_N, np.arange(total_master_pix), lonlat=True)
pixel_vecs = hp.ang2vec(lons, lats, lonlat=True) 

# 2. Get the 3D vector for the Sun
sun_vec = hp.ang2vec(sun_lon_deg, sun_lat_deg, lonlat=True) 

# 3. Calculate True Solar Elevation for every pixel
dot_prods = np.sum(pixel_vecs * sun_vec, axis=1)
dot_prods = np.clip(dot_prods, -1.0, 1.0)
solar_elev_rad = np.arcsin(dot_prods)

# 4. Planetary Shadow (Nighttime)
global_shadow_mask = solar_elev_rad <= 0.0
daytime_mask = solar_elev_rad > 0.0

day_vecs = pixel_vecs[daytime_mask]
day_elevs = real_map[daytime_mask]
day_solar_elev_rad = solar_elev_rad[daytime_mask]

print(f"   * Nighttime pixels blocked: {np.sum(~daytime_mask):,}")
print(f"   * Ray-tracing daytime pixels: {np.sum(daytime_mask):,}...")

# 5. Calculate 3D tangent directions
dot_RS = dot_prods[daytime_mask][:, np.newaxis]
tangent_vecs = sun_vec - (dot_RS * day_vecs)

norms = np.linalg.norm(tangent_vecs, axis=1)[:, np.newaxis]
norms[norms == 0] = 1e-10 
tangent_vecs = tangent_vecs / norms

num_steps = 50
step_size_m = 1000.0 
lunar_radius_m = 1737400.0
step_angle_rad = step_size_m / lunar_radius_m

day_shadowed = np.zeros(len(day_vecs), dtype=bool)

# March the rays!
for step in range(1, num_steps + 1):
    alpha = step * step_angle_rad
    ray_pos_vec = (day_vecs * np.cos(alpha)) + (tangent_vecs * np.sin(alpha))
    step_pixels = hp.vec2pix(master_N, ray_pos_vec[:, 0], ray_pos_vec[:, 1], ray_pos_vec[:, 2])
    terrain_elevations = real_map[step_pixels]
    dist_m = step * step_size_m
    ray_elevations = day_elevs + (dist_m * np.tan(day_solar_elev_rad))
    
    blocks_sun = terrain_elevations > ray_elevations
    day_shadowed = day_shadowed | blocks_sun

# Apply shadows back to the master mask
global_shadow_mask[daytime_mask] = day_shadowed
print("-> Shadow Map successfully generated!")

# --- Original (0,0) Baseline Calculation ---
original_pixels = hp.ang2pix(master_N, base_theta, base_phi)
original_elevations = real_map[original_pixels]

# EXPLICIT DAYTIME ISOLATION FOR SURVIVAL RATES
orig_day_mask = daytime_mask[original_pixels]
orig_day_robot_count = np.sum(orig_day_mask)
orig_day_dead = np.sum((original_elevations < crater_threshold) & global_shadow_mask[original_pixels] & orig_day_mask)
orig_day_survival_pct = ((orig_day_robot_count - orig_day_dead) / orig_day_robot_count) * 100 if orig_day_robot_count > 0 else 0.0

# ==========================================
# 3. CALCULATE EXACT BUCKET DEVIATION 
# ==========================================
bucket_res_rad = hp.nside2resol(swarm_N)
bucket_res_deg = np.degrees(bucket_res_rad)
deviation = bucket_res_deg / 2.0

print("\n==========================================")
print("SWARM BUCKET MATHEMATICS")
print(f"Bucket Angular Resolution: {bucket_res_deg:.3f}°")
print(f"Max Required Deviation:    +/- {deviation:.3f}°")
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

fine_lons = np.linspace(min_lon, max_lon, 100)
fine_lats = np.linspace(min_lat, max_lat, 100)

fewest_dead_daytime = orig_day_dead
best_axis = (target_lon, target_lat)
best_theta = base_theta
best_phi = base_phi
best_elevations = original_elevations
best_pixels = original_pixels
best_day_robot_count = orig_day_robot_count

micro_searches = len(fine_lons) * len(fine_lats)
m_search = 0

for lon in fine_lons:
    for lat in fine_lats:
        m_search += 1
        
        r = hp.Rotator(rot=(lon, lat, 0), deg=True)
        rot_theta, rot_phi = r(base_theta, base_phi)
        
        landing_pixels = hp.ang2pix(master_N, rot_theta, rot_phi)
        robot_elevations = real_map[landing_pixels]
        
        current_day_mask = daytime_mask[landing_pixels]
        current_day_count = np.sum(current_day_mask)
        
        # Dead hits ONLY in the daytime
        dead_hits_day = np.sum((robot_elevations < crater_threshold) & global_shadow_mask[landing_pixels] & current_day_mask)
        
        if dead_hits_day < fewest_dead_daytime:
            fewest_dead_daytime = dead_hits_day
            best_axis = (lon, lat)
            best_theta = rot_theta
            best_phi = rot_phi
            best_elevations = robot_elevations
            best_pixels = landing_pixels
            best_day_robot_count = current_day_count
            
        if(m_search % 2500 == 0): print(f"  {m_search} / {micro_searches} ")

best_day_saved = np.sum((best_elevations < crater_threshold) & ~global_shadow_mask[best_pixels] & daytime_mask[best_pixels])
optimal_day_survival_pct = ((best_day_robot_count - fewest_dead_daytime) / best_day_robot_count) * 100 if best_day_robot_count > 0 else 0.0

print("\n==========================================")
print(f"MICRO-SEARCH COMPLETE")
print(f"Optimal Micro-Tilt Axis: Longitude {best_axis[0]:.3f}°, Latitude {best_axis[1]:.3f}°")
print(f"Optimal Casualties (DAYTIME): {fewest_dead_daytime} dead out of {best_day_robot_count} daylight robots ({optimal_day_survival_pct:.2f}% Daytime Survival)")
print(f"Optimal Crater Robots Saved by Sunlight: {best_day_saved}")
print("==========================================")

# ==========================================
# 5. VISUALIZE THE OPTIMAL TILT
# ==========================================
print("-> Rendering Optimal Map...")

fig = plt.figure(figsize=(14, 9))

hp.orthview(
    real_map, 
    title=f"Optimized Micro-Tilt | Daytime Survival: {optimal_day_survival_pct:.2f}%\nSaved by Sun: {best_day_saved} | Lat: {best_axis[1]:.3f}°, Lon: {best_axis[0]:.3f}°",
    cmap='gray', 
    min=np.min(real_map), max=np.max(real_map),
    rot=(0, 0, 0), 
    fig=fig.number
)

# Masks for plotting (Separating Day and Night)
opt_night_mask = ~daytime_mask[best_pixels]
opt_safe_day_mask = (best_elevations >= crater_threshold) & daytime_mask[best_pixels]
opt_saved_day_mask = (best_elevations < crater_threshold) & ~global_shadow_mask[best_pixels] & daytime_mask[best_pixels]
opt_dead_day_mask = (best_elevations < crater_threshold) & global_shadow_mask[best_pixels] & daytime_mask[best_pixels]

# Draw the scatter points over the map
hp.projscatter(best_theta[opt_safe_day_mask], best_phi[opt_safe_day_mask], color='green', s=1, alpha=1, marker='o', label="Safe Plains (Day)")
hp.projscatter(best_theta[opt_saved_day_mask], best_phi[opt_saved_day_mask], color='green', s=1, alpha=1.0, marker='o', label="Crater (Sunlit)")
hp.projscatter(best_theta[opt_dead_day_mask], best_phi[opt_dead_day_mask], color='red', s=1, alpha=1.0, marker='x', label="Crater (Shadowed)")
hp.projscatter(best_theta[opt_night_mask], best_phi[opt_night_mask], color='red', s=1, alpha=1, marker='x', label="Nighttime (Offline)")

plt.tight_layout()
plt.savefig('swarm_optimal_tilt_global.jpg', dpi=300, bbox_inches='tight')
print("-> Render complete! Check 'swarm_optimal_tilt_global.jpg'")
plt.show()