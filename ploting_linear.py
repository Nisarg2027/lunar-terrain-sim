import numpy as np
import healpy as hp
import matplotlib.pyplot as plt

print("--- AUTOMATED BATCH PROCESSING: EQUAL-ELEMENT BINS (LINEAR X-AXIS) ---")

# ==========================================
# 1. SETUP AND LOAD (RUNS ONLY ONCE)
# ==========================================
print("Loading NASA dataset...")
try:
    moon_data = np.load('high_res_spherical_data.npy', mmap_mode='r')
except FileNotFoundError:
    print("File is missing :(")
    exit()

print(f"Data shape: {moon_data.shape}")
t = np.roll(moon_data[::1, ::1, 0], 1440, axis=0).flatten()
p = np.roll(moon_data[::1, ::1, 1], 1440, axis=0).flatten()
h = np.roll(moon_data[::1, ::1, 2], 1440, axis=0).flatten() * 1000.0

bigN = 256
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
n_values = [1, 2, 4, 8, 16, 32, 128]
num_iterations = 100  # Number of times to run the random dropout for averaging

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

    # Accumulators for our 100 statistical runs
    sum_cl_drop = np.zeros_like(cl_orig, dtype=float)
    sum_cl_rep = np.zeros_like(cl_orig, dtype=float)

    # --- THE AVERAGING LOOP ---
    for iteration in range(num_iterations):
        if (iteration + 1) % 10 == 0 or iteration == 0: 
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

        # Accumulate the C_l array data
        sum_cl_drop += cl_drop_run
        sum_cl_rep += cl_rep_run

    # --- CALCULATE THE FINAL STATISTICAL AVERAGES ---
    avg_cl_drop = sum_cl_drop / num_iterations
    avg_cl_rep = sum_cl_rep / num_iterations

    # ==========================================
    # 3. CALCULATE RATIOS
    # ==========================================
    print("Calculating Averaged Ratios...")
    
    with np.errstate(divide='ignore', invalid='ignore'):
        ratio_orig = np.ones_like(cl_orig) # Always exactly 1.0
        ratio_drop = np.where(cl_orig != 0, avg_cl_drop / cl_orig, 0)
        ratio_rep  = np.where(cl_orig != 0, avg_cl_rep / cl_orig, 0)

    # ==========================================
    # 4. BINNING THE SPECTRUM (EQUAL ELEMENTS & LINEAR CENTERS)
    # ==========================================
    print("Binning the power spectrum into linearly centered chunks...")
    
    # We skip l=0, ensuring a clean plot
    l_clean = l_arr[1:]
    ratio_drop_clean = ratio_drop[1:]
    ratio_rep_clean = ratio_rep[1:]

    # Only apply binning if we have enough data points to actually form buckets
    if len(l_clean) > 20:
        num_bins = 20
        if n == 128:
            num_bins = 100
            
        # 1. SPLIT DATA INTO EQUAL CHUNKS
        l_chunks = np.array_split(l_clean, num_bins)
        drop_chunks = np.array_split(ratio_drop_clean, num_bins)
        rep_chunks = np.array_split(ratio_rep_clean, num_bins)
        
        # 2. CALCULATE EXACT BOUNDARIES FOR THE GRAY LINES FIRST
        bins = [l_clean[0]] 
        for i in range(len(l_chunks) - 1):
            if len(l_chunks[i]) > 0 and len(l_chunks[i+1]) > 0:
                edge = (l_chunks[i][-1] + l_chunks[i+1][0]) / 2.0
                bins.append(edge)
        bins.append(l_clean[-1])
        
        # 3. FORCE PLOT POINTS TO THE EXACT VISUAL CENTER OF THE BINS (Linear Axis = Arithmetic Mean)
        l_plot = np.array([(bins[i] + bins[i+1]) / 2.0 for i in range(len(bins)-1)])
        
        # 4. CALCULATE AVERAGES FOR Y-AXIS
        ratio_drop_plot = np.array([np.mean(chunk) for chunk in drop_chunks if len(chunk) > 0])
        ratio_rep_plot = np.array([np.mean(chunk) for chunk in rep_chunks if len(chunk) > 0])

    else:
        l_plot = l_clean
        ratio_drop_plot = ratio_drop_clean
        ratio_rep_plot = ratio_rep_clean

    # ==========================================
    # 5. DRAW AND SAVE POWER SPECTRUM RATIO
    # ==========================================
    print("Plotting and rendering Ratio Spectrum with Data Table...")

    fig = plt.figure(figsize=(16, 9))
    ax = fig.add_subplot(1, 1, 1)
    
    ax.plot(l_plot, np.ones_like(l_plot), label="1. Original Baseline", color='black', linewidth=3, marker='o', markersize=4)
    ax.plot(l_plot, ratio_drop_plot, label=f"2. Dropped Map Ratio ({num_iterations}-Run Avg, Binned)", color='red', alpha=0.8, linewidth=2, linestyle='-', marker='o', markersize=4)
    ax.plot(l_plot, ratio_rep_plot, label=f"3. Repaired Map Ratio ({num_iterations}-Run Avg, Binned)", color='green', alpha=0.9, linewidth=2, marker='o', markersize=4)
    
    ax.set_title(f'Equal-Element Binned Power Spectrum Ratio - Cutoff l={max_l} for N={n}', fontsize=18, fontweight='bold')
    ax.set_xlabel('Multipole Moment ($l$)', fontsize=16)
    ax.set_ylabel('Ratio (Linear Axis)', fontsize=16)

    # --- X-Axis is Linear ---
    ax.set_xscale('linear')
    
    # DRAW BIN BOUNDARIES
    if len(l_clean) > 20:
        for bin_edge in bins:
            ax.axvline(x=bin_edge, color='gray', linestyle='solid', alpha=0.5, linewidth=1)
            
    # --- FIXED Y-AXIS FORMATTING ---
    if n != 128:
        ax.set_ylim(0, 5)
        ax.set_yticks(np.arange(0, 5, 1))
        ax.axhline(1.0, color='black', linewidth=1.5, linestyle='-')
    else:
        ax.set_ylim(0, 11)
        ax.set_yticks(np.arange(0, 12, 1))
        ax.axhline(1.0, color='black', linewidth=1.5, linestyle='-')

    # --- ADDING THE DATA TABLE ---
    start_idx = 1
    end_idx = -1

    col_labels = ['Map State', f'Ratio start (l={l_arr[start_idx]})', f'Ratio cutoff (l={l_arr[end_idx]})']
    cell_text = [
        ['1. Original Map', '1.00x', '1.00x'],
        ['2. Dropped (Avg)', f'{ratio_drop_clean[0]:.2f}x', f'{ratio_drop_clean[-1]:.2f}x'],
        ['3. Repaired (Avg)', f'{ratio_rep_clean[0]:.2f}x', f'{ratio_rep_clean[-1]:.2f}x']
    ]

    # Adjusted bbox back to its original size since Poisson column is gone
    table = ax.table(
        cellText=cell_text, 
        colLabels=col_labels, 
        loc='upper left', 
        cellLoc='center', 
        bbox=[0.02, 0.78, 0.40, 0.18] 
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
    filename = f'avg_linear_binned_ratio_N{n}.jpg'
    plt.savefig(filename, dpi=200, bbox_inches='tight')
    plt.close(fig)

    plt.close('all')
    print(f"-> Successfully saved {filename}")

print("\n==========================================")
print("BATCH PROCESSING COMPLETE! All Linear Equal-Element graphs generated.")
print("==========================================")