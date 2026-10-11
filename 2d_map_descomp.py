import numpy as np
import healpy as hp
import matplotlib.pyplot as plt

print("--- AUTOMATED BATCH PROCESSING: BINNED POWER SPECTRUM (ACTUAL C_l) ---")

# ==========================================
# 1. SETUP AND LOAD (RUNS ONLY ONCE)
# ==========================================
print("Loading massive NASA dataset into RAM...")
try:
    moon_data = np.load('high_res_spherical_data.npy', mmap_mode='r')
except FileNotFoundError:
    print("File is missing :(")
    exit()

print(f"Data shape: {moon_data.shape}")
t = np.roll(moon_data[::1, ::1, 0], 1440, axis=0).flatten()
p = np.roll(moon_data[::1, ::1, 1], 1440, axis=0).flatten()
h = np.roll(moon_data[::1, ::1, 2], 1440, axis=0).flatten() * 1000.0

bigN = 512
totalPix = hp.nside2npix(bigN)
pix_idx = hp.ang2pix(bigN, t, p)

sum_h = np.bincount(pix_idx, weights=h, minlength=totalPix)
cnt_h = np.bincount(pix_idx, minlength=totalPix)

is_good = cnt_h > 0
real_map = np.zeros(totalPix)
real_map[is_good] = sum_h[is_good] / cnt_h[is_good]
real_map[~is_good] = np.mean(real_map[is_good])

del moon_data, t, p, h, sum_h, cnt_h, pix_idx

# ==========================================
# 2. THE BATCH PROCESSING LOOP
# ==========================================
n_values = [1, 2, 4, 8, 16, 32, 64, 128, 256]
num_iterations = 10  # Number of times to run the random dropout for averaging

for n in n_values:
    print(f"\n==========================================")
    print(f"-> STARTING GENERATION FOR N={n} (Averaging {num_iterations} runs)")
    print(f"==========================================")
    
    # Calculate the BASE map and its power spectrum exactly ONCE
    original_map = hp.ud_grade(real_map, n)
    max_l = 3 * n - 1
    cl_orig = hp.anafast(original_map, lmax=max_l)
    l_arr = np.arange(len(cl_orig))
    
    npix_current = len(original_map)
    num_to_drop = int(0.10 * npix_current)

    # Accumulators for our 10 statistical runs
    sum_cl_drop = np.zeros_like(cl_orig, dtype=float)
    sum_cl_rep = np.zeros_like(cl_orig, dtype=float)

    # --- THE AVERAGING LOOP ---
    for iteration in range(num_iterations):
        if (iteration + 1) % 2 == 0 or iteration == 0:
            print(f"   Processing iteration {iteration + 1}/{num_iterations}...")

        # 1. Randomized Dropout
        dropped_map = np.copy(original_map)
        drop_indices = np.random.choice(npix_current, num_to_drop, replace=False)
        dropped_map[drop_indices] = np.nan

        # 2. Local Neighbor Repair
        repaired_map = np.copy(dropped_map)
        neighbors = hp.get_all_neighbours(n, drop_indices)

        for i in range(len(drop_indices)):
            bad_pixel = drop_indices[i]
            pixel_neighbors = neighbors[:, i]
            
            valid_neighbors = []
            for neighbor_idx in pixel_neighbors:
                if neighbor_idx != -1 and not np.isnan(dropped_map[neighbor_idx]):
                    valid_neighbors.append(neighbor_idx)
                    
            if len(valid_neighbors) > 0:
                repaired_map[bad_pixel] = np.mean(dropped_map[valid_neighbors])
            else:
                repaired_map[bad_pixel] = np.mean(original_map)

        # 3. Calculate Power Spectra for this specific run
        cl_drop_run = hp.anafast(np.nan_to_num(dropped_map, nan=0.0), lmax=max_l)
        cl_rep_run = hp.anafast(repaired_map, lmax=max_l)

        # Accumulate the raw C_l data
        sum_cl_drop += cl_drop_run
        sum_cl_rep += cl_rep_run

    # --- CALCULATE THE FINAL STATISTICAL AVERAGES ---
    avg_cl_drop = sum_cl_drop / num_iterations
    avg_cl_rep = sum_cl_rep / num_iterations

    # ==========================================
    # 3. BINNING THE RAW SPECTRUM (BANDPOWERS)
    # ==========================================
    print("Binning the raw power spectrum to smooth high-frequency variance...")
    
    # We skip l=0, ensuring a clean logarithmic plot
    l_clean = l_arr[1:]
    cl_orig_clean = cl_orig[1:]
    cl_drop_clean = avg_cl_drop[1:]
    cl_rep_clean = avg_cl_rep[1:]

    # Only apply binning if we have enough data points to actually form buckets (prevents errors on N=1, 2, 4)
    if len(l_clean) > 20:
        num_bins = 50
        bins = np.logspace(np.log10(l_clean[0]), np.log10(l_clean[-1]), num_bins + 1)
        bin_indices = np.digitize(l_clean, bins)
        valid_bins = [i for i in range(1, len(bins)) if np.sum(bin_indices == i) > 0]
        
        # Calculate the average C_l inside each bucket
        l_plot = np.array([np.mean(l_clean[bin_indices == i]) for i in valid_bins])
        cl_orig_plot = np.array([np.mean(cl_orig_clean[bin_indices == i]) for i in valid_bins])
        cl_drop_plot = np.array([np.mean(cl_drop_clean[bin_indices == i]) for i in valid_bins])
        cl_rep_plot = np.array([np.mean(cl_rep_clean[bin_indices == i]) for i in valid_bins])
    else:
        l_plot = l_clean
        cl_orig_plot = cl_orig_clean
        cl_drop_plot = cl_drop_clean
        cl_rep_plot = cl_rep_clean

    # ==========================================
    # 4. DRAW AND SAVE POWER SPECTRUM
    # ==========================================
    print("Plotting and rendering C_l Spectrum with Data Table...")

    fig = plt.figure(figsize=(16, 9))
    ax = fig.add_subplot(1, 1, 1)
    
    # Plot the final, smoothed raw power lines
    ax.plot(l_plot, cl_orig_plot, label="1. Original Baseline", color='black', linewidth=3)
    ax.plot(l_plot, cl_drop_plot, label=f"2. Dropped Map ({num_iterations}-Run Avg, Binned)", color='red', alpha=0.8, linewidth=2, linestyle='--')
    ax.plot(l_plot, cl_rep_plot, label=f"3. Repaired Map ({num_iterations}-Run Avg, Binned)", color='green', alpha=0.9, linewidth=2)

    ax.set_title(f'Binned Angular Power Spectrum ($C_l$) - Cutoff l={max_l}', fontsize=18, fontweight='bold')
    ax.set_xlabel('Multipole Moment ($l$) - Physical Scale', fontsize=16)
    ax.set_ylabel('Power ($C_l$) - Variance (Log Axis)', fontsize=16)

    # Both X and Y axes must be Logarithmic for raw C_l data
    ax.set_xscale('log')
    ax.set_yscale('log')

    # --- ADDING THE DATA TABLE ---
    start_idx = 0
    end_idx = -1

    # Using the raw data for the table, formatted in scientific notation (.2e)
    col_labels = ['Map State', f'Raw Power start (l={l_clean[start_idx]})', f'Raw Power cutoff (l={l_clean[end_idx]})']
    cell_text = [
        ['1. Original Map', f'{cl_orig_clean[start_idx]:.2e}', f'{cl_orig_clean[end_idx]:.2e}'],
        ['2. Dropped (Avg)', f'{cl_drop_clean[start_idx]:.2e}', f'{cl_drop_clean[end_idx]:.2e}'],
        ['3. Repaired (Avg)', f'{cl_rep_clean[start_idx]:.2e}', f'{cl_rep_clean[end_idx]:.2e}']
    ]

    # Moved to BOTTOM LEFT so it doesn't overlap the high-power values at the top left of the graph
    table = ax.table(
        cellText=cell_text, 
        colLabels=col_labels, 
        loc='lower left', 
        cellLoc='center', 
        bbox=[0.02, 0.03, 0.40, 0.18] 
    )
    
    table.auto_set_font_size(False)
    table.set_fontsize(12)

    for (row, col), cell in table.get_celld().items():
        if row == 0:
            cell.set_text_props(weight='bold', color='black')
            cell.set_facecolor('#e0e0e0') 
        elif row == 1:
            cell.set_text_props(weight='bold', color='black')
        elif row == 2:
            cell.set_text_props(weight='bold', color='darkred')
        elif row == 3:
            cell.set_text_props(weight='bold', color='darkgreen')

    ax.grid(True, which="both", ls="--", alpha=0.4)
    ax.legend(fontsize=14, loc='upper right') 
    
    plt.tight_layout()
    filename = f'avg_binned_actual_cl_N{n}.jpg'
    plt.savefig(filename, dpi=200, bbox_inches='tight')
    plt.close(fig)

    plt.close('all')
    print(f"-> Successfully saved {filename}")

print("\n==========================================")
print("BATCH PROCESSING COMPLETE! All 9 Binned C_l Spectrum graphs generated.")
print("==========================================")