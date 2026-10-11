import numpy as np
import healpy as hp
import matplotlib.pyplot as plt

print("--- FULL RESOLUTION MEMORY-MAPPED PIPELINE ---")

# ==========================================
# 1. INITIALIZE MASTER HIGH-RES CANVAS
# ==========================================
bigN = 1024
totalPix = hp.nside2npix(bigN)

# Allocate the small accumulator arrays in RAM (~100MB each)
sum_h = np.zeros(totalPix, dtype=np.float64)
cnt_h = np.zeros(totalPix, dtype=np.int64)

# ==========================================
# 2. LAUNCH MEMORY-MAPPED LOADING
# ==========================================
print("-> Attaching to disk file using mmap_mode...")
try:
    # mmap_mode='r' keeps the 3.1 GB file safely on the hard drive
    moon_mmap = np.load('high_res_spherical_data.npy', mmap_mode='r')
except FileNotFoundError:
    print("[!] File missing. Ensure high_res_spherical_data.npy is in this directory.")
    exit()

num_rows = moon_mmap.shape[0]
midpoint = 1440

# Define our two passes to completely replicate the global np.roll() without using RAM
slices = [
    ("Bottom Half (to be rolled to top)", slice(midpoint, num_rows)),
    ("Top Half (to be rolled to bottom)", slice(0, midpoint))
]

# ==========================================
# 3. CHUNKED ACCUMULATION (ZERO DOWNSAMPLING)
# ==========================================
for label, row_slice in slices:
    print(f"   Processing {label} at full resolution...")
    
    # Extract only this section from disk. We use [::1, ::1] to process EVERY single pixel.
    chunk_theta = moon_mmap[row_slice, ::1, 0].flatten()
    chunk_phi   = moon_mmap[row_slice, ::1, 1].flatten()
    chunk_elev  = moon_mmap[row_slice, ::1, 2].flatten() * 1000.0 # Convert km to meters
    
    # Bin this specific chunk into our master counters
    pix_idx = hp.ang2pix(bigN, chunk_theta, chunk_phi)
    
    sum_h += np.bincount(pix_idx, weights=chunk_elev, minlength=totalPix)
    cnt_h += np.bincount(pix_idx, minlength=totalPix)
    
    # Explicitly wipe chunk variables to force garbage collection before next pass
    del chunk_theta, chunk_phi, chunk_elev, pix_idx

# ==========================================
# 4. FINAL SURFACE SYNTHESIS
# ==========================================
print("-> Finalizing ground truth surface map...")
is_good = cnt_h > 0
real_map = np.zeros(totalPix)
real_map[is_good] = sum_h[is_good] / cnt_h[is_good]
real_map[~is_good] = np.mean(real_map[is_good])

min_c = np.min(real_map)
max_c = np.max(real_map)

# Free accumulator arrays to maximize processing headroom for Spherical Harmonics
del sum_h, cnt_h

# ==========================================
# 5. THE AUTOMATED BATCH LOOP (N = 1 to 1024)
# ==========================================
# HEALPix strictly requires powers of 2
n_values = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024]

for n in n_values:
    print(f"\n---> Processing N={n}...")
    
    print("  - making the blocky map...")
    healpix_map = hp.ud_grade(real_map, n)
    
    print("  - doing interpolation...")
    max_l = 3 * n - 1
    waves = hp.map2alm(healpix_map, lmax=max_l)
    smooth_map = hp.alm2map(waves, nside=bigN, lmax=max_l)

    # ==========================================
    # 6. SAVE ARTIFACTS (MAXIMUM SCREEN SPACE)
    # ==========================================
    # We use a 2:1 aspect ratio because cartview unrolls a sphere into a rectangle
    
    # --- SAVE PLOT 1: THE BLOCKY MAP ---
    print(f"  - Saving n={n}_healpix.jpg...")
    plt.figure(figsize=(10, 5))
    hp.cartview(
        healpix_map, 
        lonra=[-180, 180], latra=[-90, 90], rot=(-180, 0, 0), flip='geo',
        cmap='gray', min=min_c, max=max_c,
        title="",        # <-- Removes the title text to save space
        cbar=False       # <-- Removes the colorbar to save space
    )
    # bbox_inches='tight' and pad_inches=0 eliminate the white borders completely
    plt.savefig(f"n={n}_healpix.jpg", bbox_inches='tight', pad_inches=0, dpi=300)
    plt.close() 

    # --- SAVE PLOT 2: THE SMOOTH MAP ---
    print(f"  - Saving n={n}_interpolated.jpg...")
    plt.figure(figsize=(10, 5))
    hp.cartview(
        smooth_map, 
        lonra=[-180, 180], latra=[-90, 90], rot=(-180, 0, 0), flip='geo',
        cmap='gray', min=min_c, max=max_c,
        title="",        # <-- Removes the title text to save space
        cbar=False       # <-- Removes the colorbar to save space
    )
    # bbox_inches='tight' and pad_inches=0 eliminate the white borders completely
    plt.savefig(f"n={n}_interpolated.jpg", bbox_inches='tight', pad_inches=0, dpi=300)
    plt.close() 

print("\n--- BATCH GENERATION COMPLETE! ---")