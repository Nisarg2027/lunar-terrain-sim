import numpy as np

print("Loading 3.1 GB dataset... This will take a few seconds.")
# Load the file
physics_map = np.load('high_res_spherical_data.npy')

# Extract the Theta (Colatitude) and Elevation layers
theta_matrix = physics_map[:, :, 0]
elevation_matrix = physics_map[:, :, 2]

# Flatten them so we can analyze the points easily
theta = theta_matrix.flatten()
elevation = elevation_matrix.flatten()

print("\n--- GLOBAL DATA HEALTH ---")
missing_nans = np.isnan(elevation).sum()
missing_zeros = (elevation == 0.0).sum()
print(f"Total NaN (Empty) points: {missing_nans:,}")
print(f"Total pure Zero points: {missing_zeros:,}")

print("\n--- NORTH POLE DIAGNOSTIC ---")
# Isolate points within ~5 degrees of the exact North Pole (Theta < 0.087 radians)
pole_mask = theta < 0.087
pole_elevations = elevation[pole_mask]

print(f"Total points recorded near North Pole: {len(pole_elevations):,}")

if len(pole_elevations) > 0:
    min_elev = np.min(pole_elevations)
    max_elev = np.max(pole_elevations)
    roughness = np.std(pole_elevations)
    
    print(f"Lowest Point: {min_elev:.2f} meters")
    print(f"Highest Point: {max_elev:.2f} meters")
    print(f"Standard Deviation (Roughness): {roughness:.2f}")
    
    if roughness == 0.0 or roughness < 1.0:
        print("\n[!] WARNING: The pole has zero roughness. The data is artificially flat or missing!")
    else:
        print("\n[+] The pole has natural variance. The smooth look might be a rendering artifact.")