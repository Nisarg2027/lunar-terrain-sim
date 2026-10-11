import numpy as np

print("Loading 3.1 GB dataset for Full Global Scan...")
physics_map = np.load('high_res_spherical_data.npy')
elevation = physics_map[:, :, 2]

total_points = elevation.size
print(f"Total points scanning: {total_points:,}\n")

print("Scanning for artificially flat geometry (Gradient Check)...")
# We calculate the exact difference in height between every single pixel and its neighbor
diff_x = np.abs(np.diff(elevation, axis=0))
diff_y = np.abs(np.diff(elevation, axis=1))

# If the difference is exactly 0.0, the ground is completely, mathematically flat
flat_x = (diff_x == 0.0).sum()
flat_y = (diff_y == 0.0).sum()

print(f"Points perfectly identical to their neighbor (Vertical): {flat_x:,}")
print(f"Points perfectly identical to their neighbor (Horizontal): {flat_y:,}")

# Subtract the 46,092 known fake pole pixels so they don't skew the results
adjusted_flat = max(flat_x, flat_y) - 46092
fake_percentage = (adjusted_flat / total_points) * 100

print(f"\nPercentage of Artificial Flat Data (excluding poles): {fake_percentage:.4f}%")

if fake_percentage > 1.0:
    print("\n[!] WARNING: Massive flat zones detected. The map is smooth because the data is low resolution!")
else:
    print("\n[+] The data is structurally sound. The smoothness was just the Mayavi graphics engine blurring the shadows.")