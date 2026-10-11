import numpy as np
import tifffile

print("Loading 1GB Satellite TIFF Map...")
print("(This might take a minute and will spike your RAM)")

try:
    # Read the raw satellite image
    image_data = tifffile.imread('moon_map_64ppd.tif')
except Exception as e:
    print(f"Error loading TIFF: {e}")
    exit()

print(f"\n--- IMAGE METADATA ---")
print(f"Dimensions: {image_data.shape} (Height x Width)")
total_pixels = image_data.size
print(f"Total Pixels: {total_pixels:,}")

print("\n--- SCANNING FOR MISSING DATA ---")
# Satellites don't leave pixels "blank". If a sensor breaks or misses a spot, 
# it writes a highly specific "NoData" flag into the image.

# 1. Check for pure black/flat zeros
missing_zeros = (image_data == 0).sum()

# 2. Check for Not-a-Number values
missing_nans = np.isnan(image_data).sum()

# 3. Check for standard Geospatial NoData flags
# NASA and the ESA usually use extreme negative numbers to represent missing data
missing_neg_9999 = (image_data == -9999).sum()
missing_neg_32768 = (image_data == -32768).sum()

print(f"Pure Zeros (0.0): {missing_zeros:,}")
print(f"NaN Values: {missing_nans:,}")
print(f"NASA 'NoData' Flag (-9999): {missing_neg_9999:,}")
print(f"ESA 'NoData' Flag (-32768): {missing_neg_32768:,}")

total_missing = missing_nans + missing_zeros + missing_neg_9999 + missing_neg_32768
percent_missing = (total_missing / total_pixels) * 100

print(f"\n--- FINAL DIAGNOSIS ---")
print(f"Total Missing/Fake Pixels: {total_missing:,}")
print(f"Percentage of Map Missing: {percent_missing:.2f}%")

if percent_missing > 0:
    print("\n[!] The satellite missed spots. This TIFF contains NoData holes.")
else:
    print("\n[+] The TIFF is a 100% complete global map with no sensor blind spots.")
