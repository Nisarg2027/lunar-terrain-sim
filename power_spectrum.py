import numpy as np
import healpy as hp
import matplotlib.pyplot as plt
import matplotlib.cm as cm

print("--- LUNAR ANGULAR POWER SPECTRUM ANALYSIS ---")

# ==========================================
# 1. LOAD DATA & BUILD N=512 GROUND TRUTH
# ==========================================
bigN = 512
totalPix = hp.nside2npix(bigN)

print("-> Loading memory-mapped NASA dataset (Single Pass)...")
moon_mmap = np.load('high_res_spherical_data.npy', mmap_mode='r')

# Flattening the entire array at once (No slicing)
print("-> Processing all 3D coordinates...")
all_theta = moon_mmap[:, ::1, 0].flatten()
all_phi   = moon_mmap[:, ::1, 1].flatten()
all_elev  = moon_mmap[:, ::1, 2].flatten() * 1000.0

# Binning data into HEALPix buckets
print("-> Binning data into HEALPix array...")
pix_idx = hp.ang2pix(bigN, all_theta, all_phi)

sum_h = np.bincount(pix_idx, weights=all_elev, minlength=totalPix)
cnt_h = np.bincount(pix_idx, minlength=totalPix)

real_map = np.zeros(totalPix)
is_good = cnt_h > 0
real_map[is_good] = sum_h[is_good] / cnt_h[is_good]
real_map[~is_good] = np.mean(real_map[is_good])

# Immediately delete the massive arrays to free up RAM
del sum_h, cnt_h, moon_mmap, all_theta, all_phi, all_elev

# ==========================================
# 2. CALCULATE SPECTRA & PLOT
# ==========================================
print("-> Calculating Ground Truth Power Spectrum (N=512)...")
# Calculate C_l for the master map
cl_truth = hp.anafast(real_map, lmax=3*bigN-1)
l_truth = np.arange(len(cl_truth))

# Initialize the plot
plt.figure(figsize=(14, 8))

# Plot the Truth in a thick black line
plt.loglog(l_truth, cl_truth, label='Ground Truth (N=512)', color='black', linewidth=3)

# Define our test resolutions and grab some nice colors for the graph
n_values = [1, 2, 4,8,16,32,64,128,256]
colors = cm.plasma(np.linspace(0, 0.9, len(n_values)))

for i, n in enumerate(n_values):
    print(f"-> Processing N={n}...")
    
    # 1. Crush the map down to resolution N
    degraded_map = hp.ud_grade(real_map, n)
    
    # 2. Calculate its power spectrum
    lmax = 3 * n - 1
    cl = hp.anafast(degraded_map, lmax=lmax)
    l = np.arange(len(cl))
    
    # 3. Plot it
    plt.loglog(l, cl, label=f'N={n} (Max Freq l={lmax})', color=colors[i], linewidth=2, alpha=0.8)

# ==========================================
# 3. GRAPH FORMATTING
# ==========================================
plt.title('Angular Power Spectrum of Lunar Topography across HEALPix Resolutions', fontsize=16, fontweight='bold')
plt.xlabel('Multipole Moment ($l$) - Physical Scale (Lower is Larger)', fontsize=14)
plt.ylabel('Power ($C_l$) - Topographic Variance', fontsize=14)

# Add gridlines to make it easy to read on the log scale
plt.grid(True, which="both", ls="--", alpha=0.4)
plt.legend(loc='lower left', fontsize=10, ncol=2)

plt.tight_layout()
plt.savefig('angular_power_spectrum_all_n.jpg', dpi=300)
print("\n-> Graph saved as angular_power_spectrum_all_n.jpg")
plt.show()