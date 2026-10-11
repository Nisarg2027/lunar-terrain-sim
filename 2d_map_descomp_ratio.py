# import numpy as np
# import healpy as hp
# import matplotlib.pyplot as plt

# print("--- AUTOMATED BATCH PROCESSING: POWER SPECTRUM ONLY ---")

# # ==========================================
# # 1. SETUP AND LOAD (RUNS ONLY ONCE)
# # ==========================================
# print("Loading massive NASA dataset into RAM...")
# try:
#     moon_data = np.load('high_res_spherical_data.npy', mmap_mode='r')
# except FileNotFoundError:
#     print("File is missing :(")
#     exit()

# print(f"Data shape: {moon_data.shape}")
# t = np.roll(moon_data[::1, ::1, 0], 1440, axis=0).flatten()
# p = np.roll(moon_data[::1, ::1, 1], 1440, axis=0).flatten()
# h = np.roll(moon_data[::1, ::1, 2], 1440, axis=0).flatten() * 1000.0

# bigN = 512
# totalPix = hp.nside2npix(bigN)
# pix_idx = hp.ang2pix(bigN, t, p)

# sum_h = np.bincount(pix_idx, weights=h, minlength=totalPix)
# cnt_h = np.bincount(pix_idx, minlength=totalPix)

# is_good = cnt_h > 0
# real_map = np.zeros(totalPix)
# real_map[is_good] = sum_h[is_good] / cnt_h[is_good]
# real_map[~is_good] = np.mean(real_map[is_good])

# del moon_data, t, p, h, sum_h, cnt_h, pix_idx

# # --- GLOBAL LOCKS FOR CONSISTENT GRAPHS ---
# print("Calculating Global Y-Axis Limits...")
# global_cl = hp.anafast(real_map, lmax=3*256-1)
# global_max_y = np.max(global_cl)

# # ==========================================
# # 2. THE BATCH PROCESSING LOOP (N = 1 to 256)
# # ==========================================
# n_values = [1, 2, 4, 8, 16, 32, 64, 128, 256]

# for n in n_values:
#     print(f"\n==========================================")
#     print(f"-> STARTING GENERATION FOR N={n}")
#     print(f"==========================================")
    
#     print(f"Making the original N={n} map...")
#     original_map = hp.ud_grade(real_map, n)

#     # --- STATE 1: 10% DROPOUT ---
#     print("Injecting 10% random missing data...")
#     dropped_map = np.copy(original_map)
#     npix_current = len(original_map)
#     num_to_drop = int(0.10 * npix_current)
#     drop_indices = np.random.choice(npix_current, num_to_drop, replace=False)
    
#     # Set dropped data strictly to Not a Number (NaN)
#     dropped_map[drop_indices] = np.nan

#     # --- STATE 2: LOCAL NEIGHBOR REPAIR ---
#     print("Repairing deactivated values with adjacent neighbors...")
#     repaired_map = np.copy(dropped_map)
#     neighbors = hp.get_all_neighbours(n, drop_indices)

#     for i in range(len(drop_indices)):
#         bad_pixel = drop_indices[i]
#         pixel_neighbors = neighbors[:, i]
        
#         valid_neighbors = []
#         for neighbor_idx in pixel_neighbors:
#             # Check against NaN mathematically using np.isnan()
#             if neighbor_idx != -1 and not np.isnan(dropped_map[neighbor_idx]):
#                 valid_neighbors.append(neighbor_idx)
                
#         if len(valid_neighbors) > 0:
#             repaired_map[bad_pixel] = np.mean(dropped_map[valid_neighbors])
#         else:
#             repaired_map[bad_pixel] = np.mean(original_map)

#     # --- STATE 3: SPHERICAL HARMONIC INTERPOLATION ---
#     print("Running spherical harmonic interpolation on the repaired map...")
#     max_l = 3 * n - 1
#     waves = hp.map2alm(repaired_map, lmax=max_l)
#     smooth_map = hp.alm2map(waves, nside=bigN, lmax=max_l)

#     # ==========================================
#     # 3. CALCULATE ANGULAR POWER SPECTRA
#     # ==========================================
#     print("Calculating Angular Power Spectra ($C_l$)...")
#     cl_orig = hp.anafast(original_map, lmax=max_l)
    
#     # Spherical integrals crash if fed a NaN. We temporarily treat NaNs as 0.0 
#     # strictly for the transform to calculate the visual leakage.
#     cl_drop = hp.anafast(np.nan_to_num(dropped_map, nan=0.0), lmax=max_l)
    
#     cl_rep  = hp.anafast(repaired_map, lmax=max_l)
#     l_arr = np.arange(len(cl_orig))

#     # ==========================================
#     # 4. DRAW AND SAVE POWER SPECTRUM ONLY
#     # ==========================================
#     print("Plotting and rendering Power Spectrum with Data Table...")

#     fig = plt.figure(figsize=(16, 9))
#     ax = fig.add_subplot(1, 1, 1)
    
#     ax.plot(l_arr, cl_orig, label="1. Original Map", color='black', linewidth=3)
#     ax.plot(l_arr, cl_drop, label="2. Dropped Map (Glitch Noise)", color='red', alpha=0.8, linewidth=2, linestyle='--')
#     ax.plot(l_arr, cl_rep, label="3. Repaired Map (Inpainted)", color='green', alpha=0.9, linewidth=2)

#     ax.set_title(f'Angular Power Spectrum Analysis (Cutoff l={max_l}) - N={n}', fontsize=18, fontweight='bold')
#     ax.set_xlabel('Multipole Moment ($l$) - Physical Scale', fontsize=16)
#     ax.set_ylabel('Power ($C_l$) - Variance (SymLog Axis)', fontsize=16)

#     ax.set_xscale('log')
#     ax.set_yscale('symlog', linthresh=1.0) 

#     ax.set_ylim(bottom=0, top=global_max_y * 1.5)
#     ax.axhline(0, color='black', linewidth=1.5, linestyle='-')

#     # --- ADDING THE DATA TABLE ---
#     start_idx = 1
#     end_idx = -1

#     col_labels = ['Map State', f'Power at start (l={l_arr[start_idx]})', f'Power at cutoff (l={l_arr[end_idx]})']
#     cell_text = [
#         ['1. Original Map', f'{cl_orig[start_idx]:.2e}', f'{cl_orig[end_idx]:.2e}'],
#         ['2. Dropped Map', f'{cl_drop[start_idx]:.2e}', f'{cl_drop[end_idx]:.2e}'],
#         ['3. Repaired Map', f'{cl_rep[start_idx]:.2e}', f'{cl_rep[end_idx]:.2e}']
#     ]

#     table = ax.table(
#         cellText=cell_text, 
#         colLabels=col_labels, 
#         loc='lower left', 
#         cellLoc='center', 
#         bbox=[0.02, 0.03, 0.40, 0.18] 
#     )
    
#     table.auto_set_font_size(False)
#     table.set_fontsize(12)

#     for (row, col), cell in table.get_celld().items():
#         if row == 0:
#             cell.set_text_props(weight='bold', color='black')
#             cell.set_facecolor('#e0e0e0') 
#         elif row == 1:
#             cell.set_text_props(weight='bold', color='black')
#         elif row == 2:
#             cell.set_text_props(weight='bold', color='darkred')
#         elif row == 3:
#             cell.set_text_props(weight='bold', color='darkgreen')

#     ax.grid(True, which="both", ls="--", alpha=0.4)
#     ax.legend(fontsize=14, loc='upper center')
    
#     plt.tight_layout()
#     filename = f'spectrum_only_N{n}.jpg'
#     plt.savefig(filename, dpi=200, bbox_inches='tight')
#     plt.close(fig)

#     plt.close('all')
#     print(f"-> Successfully saved {filename}")

# print("\n==========================================")
# print("BATCH PROCESSING COMPLETE! All 9 Power Spectrum graphs generated.")
# print("==========================================")
import numpy as np
import healpy as hp
import matplotlib.pyplot as plt

print("--- AUTOMATED BATCH PROCESSING: EQUAL-ELEMENT BINS WITH MONTE CARLO RMS ERROR ---")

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
n_values = [1, 2, 4, 8, 16, 32]
num_iterations = 1000  # Number of times to run the random dropout for averaging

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

    # --- CHANGED: Create 2D arrays to save every single iteration in memory ---
    all_cl_drop = np.zeros((num_iterations, len(cl_orig)), dtype=float)
    all_cl_rep = np.zeros((num_iterations, len(cl_orig)), dtype=float)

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

        # --- CHANGED: Store the entire array directly into the specific row for this iteration ---
        all_cl_drop[iteration, :] = cl_drop_run
        all_cl_rep[iteration, :] = cl_rep_run

    # ==========================================
    # 3. CALCULATE RATIOS ACROSS ALL 100 RUNS
    # ==========================================
    print("Calculating Ratios for all 100 iterations...")
    
    with np.errstate(divide='ignore', invalid='ignore'):
        # Divide the entire 100xL 2D arrays by the 1xL baseline array
        all_ratio_drop = np.where(cl_orig != 0, all_cl_drop / cl_orig, 0)
        all_ratio_rep  = np.where(cl_orig != 0, all_cl_rep / cl_orig, 0)

    # ==========================================
    # 4. BINNING THE SPECTRUM AND CALCULATING MONTE CARLO RMS
    # ==========================================
    print("Binning the power spectrum and computing Monte Carlo variance...")
    
    # We skip l=0
    l_clean = l_arr[1:]
    
    # Slice off the l=0 column from the 100xL 2D arrays
    all_ratio_drop_clean = all_ratio_drop[:, 1:]
    all_ratio_rep_clean = all_ratio_rep[:, 1:]

    # Calculate standard 1D averages for the Data Table
    avg_ratio_drop_clean = np.mean(all_ratio_drop_clean, axis=0)
    avg_ratio_rep_clean = np.mean(all_ratio_rep_clean, axis=0)

    if len(l_clean) > 20:
        num_bins = 20
        if n == 128:
            num_bins = 100
            
        # 1. Split indices (0 to len) into chunks to easily slice the 2D arrays
        chunk_indices = np.array_split(np.arange(len(l_clean)), num_bins)
        
        # 2. CALCULATE EXACT BOUNDARIES FOR THE GRAY LINES
        bins = [l_clean[0]] 
        for i in range(len(chunk_indices) - 1):
            if len(chunk_indices[i]) > 0 and len(chunk_indices[i+1]) > 0:
                edge = (l_clean[chunk_indices[i][-1]] + l_clean[chunk_indices[i+1][0]]) / 2.0
                bins.append(edge)
        bins.append(l_clean[-1])
        
        # 3. PLOT POINTS TO THE EXACT VISUAL CENTER OF THE BINS (Logarithmic Axis)
        l_plot = np.array([np.sqrt(bins[i] * bins[i+1]) for i in range(len(bins)-1)])
        
        # 4. BIN THE 1000 RUNS INDIVIDUALLY
        # For each chunk, average the values across the X-axis for all 100 iterations
        # This creates an array of shape (Number of Bins, 100 Iterations)
        binned_drop_runs = np.array([np.mean(all_ratio_drop_clean[:, idx], axis=1) for idx in chunk_indices if len(idx) > 0])
        binned_rep_runs  = np.array([np.mean(all_ratio_rep_clean[:, idx], axis=1)  for idx in chunk_indices if len(idx) > 0])
        
        # 5. CALCULATE MEAN AND MONTE CARLO RMS ACROSS THE 100 ITERATIONS (axis=1)
        ratio_drop_plot = np.mean(binned_drop_runs, axis=1)
        ratio_rep_plot = np.mean(binned_rep_runs, axis=1)
        
        ratio_drop_err = np.std(binned_drop_runs, axis=1)
        ratio_rep_err = np.std(binned_rep_runs, axis=1)

    else:
        # If no binning is needed, just compress the 100 iterations down to 1D mean and std arrays
        l_plot = l_clean
        ratio_drop_plot = avg_ratio_drop_clean
        ratio_rep_plot = avg_ratio_rep_clean
        
        ratio_drop_err = np.std(all_ratio_drop_clean, axis=0)
        ratio_rep_err = np.std(all_ratio_rep_clean, axis=0)

    # ==========================================
    # 5. DRAW AND SAVE POWER SPECTRUM RATIO
    # ==========================================
    print("Plotting and rendering Ratio Spectrum with Data Table...")

    fig = plt.figure(figsize=(16, 9))
    ax = fig.add_subplot(1, 1, 1)
    
    ax.plot(l_plot, np.ones_like(l_plot), label="1. Original Baseline", color='black', linewidth=3, marker='o', markersize=4)
    
    # Draw Error bars using the calculated standard deviations (RMS)
    ax.errorbar(l_plot, ratio_drop_plot, yerr=ratio_drop_err, label=f"2. Dropped Map Ratio ({num_iterations}-Run Avg, Binned)", 
                color='red', alpha=0.8, linewidth=2, linestyle='-', marker='o', markersize=4, capsize=4)
    ax.errorbar(l_plot, ratio_rep_plot, yerr=ratio_rep_err, label=f"3. Repaired Map Ratio ({num_iterations}-Run Avg, Binned)", 
                color='green', alpha=0.9, linewidth=2, marker='o', markersize=4, capsize=4)

    ax.set_title(f'Equal-Element Binned Power Spectrum Ratio - Cutoff l={max_l} for N={n}', fontsize=18, fontweight='bold')
    ax.set_xlabel('Multipole Moment ($l$)', fontsize=16)
    ax.set_ylabel('Ratio (Linear Axis)', fontsize=16)

    ax.set_xscale('log')
    
    # --- FORCE EXACT VALUES ON X-AXIS ---
    ax.set_xticks(l_clean)   
    ax.set_xticklabels([], rotation=45, ha='right', fontsize=10)   
    ax.minorticks_off()
    
    # DRAW BIN BOUNDARIES
    if len(l_clean) > 20:
        for bin_edge in bins:
            ax.axvline(x=bin_edge, color='gray', linestyle='solid' , alpha=0.5, linewidth=1)
            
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

    col_labels = ['Map State', f'Raw Ratio start (l={l_arr[start_idx]})', f'Raw Ratio cutoff (l={l_arr[end_idx]})']
    cell_text = [
        ['1. Original Map', '1.00x', '1.00x'],
        ['2. Dropped (Avg)', f'{avg_ratio_drop_clean[0]:.2f}x', f'{avg_ratio_drop_clean[-1]:.2f}x'],
        ['3. Repaired (Avg)', f'{avg_ratio_rep_clean[0]:.2f}x', f'{avg_ratio_rep_clean[-1]:.2f}x']
    ]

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
    filename = f'avg_equal_binned_ratio_N{n}.jpg'
    plt.savefig(filename, dpi=200, bbox_inches='tight')
    plt.close(fig)

    plt.close('all')
    print(f"-> Successfully saved {filename}")

print("\n==========================================")
print("BATCH PROCESSING COMPLETE! All Equal-Element Binned graphs generated.")
print("==========================================")