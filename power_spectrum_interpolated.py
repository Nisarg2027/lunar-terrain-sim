import numpy as np
import healpy as hp
import matplotlib.pyplot as plt
import matplotlib.cm as cm

print("--- INTERPOLATED LUNAR POWER SPECTRUM ANALYSIS ---")

# ==========================================
# 1. LOAD DATA & BUILD N=1024 GROUND TRUTH
# ==========================================
bigN = 1024
totalPix = hp.nside2npix(bigN)
global_lmax = 3 * bigN - 1  # The absolute maximum frequency we will analyze (3071)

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
# 2. CALCULATE MASTER SPECTRUM
# ==========================================
print("-> Calculating Ground Truth Power Spectrum (N=1024)...")
# Calculate C_l for the master map across the ENTIRE frequency range
cl_truth = hp.anafast(real_map, lmax=global_lmax)
l_truth = np.arange(len(cl_truth))

plt.figure(figsize=(14, 8))
plt.loglog(l_truth, cl_truth, label='Ground Truth (N=1024)', color='black', linewidth=3)

# ==========================================
# 3. CALCULATE INTERPOLATED SPECTRA
# ==========================================
n_values = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512]
colors = cm.plasma(np.linspace(0, 0.9, len(n_values)))

for i, n in enumerate(n_values):
    print(f"-> Processing Interpolation for N={n}...")
    
    # 1. Degrade to the blocky map
    healpix_map = hp.ud_grade(real_map, n)
    
    # 2. Extract the waves (This deletes all high-frequency data)
    n_lmax = 3 * n - 1
    waves = hp.map2alm(healpix_map, lmax=n_lmax)
    
    # 3. Interpolate back onto the massive N=1024 canvas
    smooth_map = hp.alm2map(waves, nside=bigN, lmax=n_lmax)
    
    # 4. Analyze the smooth map across the ENTIRE frequency range to expose the cutoff
    cl_smooth = hp.anafast(smooth_map, lmax=global_lmax)
    l_smooth = np.arange(len(cl_smooth))
    
    # Because log(0) causes math errors, we add a microscopic epsilon so Matplotlib can draw the plunge
    epsilon = 1e-15
    cl_safe = cl_smooth + epsilon 
    
    plt.loglog(l_smooth, cl_safe, label=f'Interpolated N={n} (Cutoff l={n_lmax})', color=colors[i], linewidth=2, alpha=0.8)

# ==========================================
# 4. GRAPH FORMATTING
# ==========================================
plt.title('Angular Power Spectrum of Interpolated Lunar Topography', fontsize=16, fontweight='bold')
plt.xlabel('Multipole Moment ($l$) - Physical Scale (Lower is Larger)', fontsize=14)
plt.ylabel('Power ($C_l$) - Topographic Variance', fontsize=14)

# Set the Y-axis limit to ignore the microscopic epsilon math noise at the bottom
plt.ylim(bottom=1e-10, top=np.max(cl_truth)*2)

plt.grid(True, which="both", ls="--", alpha=0.4)
plt.legend(loc='lower left', fontsize=10, ncol=2)

plt.tight_layout()
plt.savefig('interpolated_power_spectrum.jpg', dpi=300)
print("\n-> Graph saved as interpolated_power_spectrum.jpg")
plt.show()