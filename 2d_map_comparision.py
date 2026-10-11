import numpy as np
import healpy as hp
import matplotlib.pyplot as plt

# get input for the nside 
while True:
    try:
        user_txt = input("Type a number for N (should be power of 2): ")
        n = int(user_txt)
        
        # bitwise checking for power of 2 
        if (n != 0) and ((n & (n - 1)) == 0):
            break
        else:
            print("it has to be a power of 2. try again.")
    except ValueError:
        print("please enter a real number.")

print(f"\n--- using n={n} ---")

# load the numpy file
print("loading data...")
try:
    moon_data = np.load('high_res_spherical_data.npy')
except FileNotFoundError:
    print("file is missing :(")
    exit()

# slice the array to skip every 4 datapoint so the laptop doesn't crash
print(moon_data.shape)
t = np.roll(moon_data[::4, ::4, 0],1440,axis=0).flatten()
p = np.roll(moon_data[::4, ::4, 1],1440,axis=0).flatten()
h = np.roll(moon_data[::4, ::4, 2],1440,axis=0).flatten() * 1000 .0

# (N=1024)
bigN = 1024
totalPix = hp.nside2npix(bigN)
# figure out which bucket each point goes in
pix_idx = hp.ang2pix(bigN, t, p)

# add them up and count them to find the average height
sum_h = np.bincount(pix_idx, weights=h, minlength=totalPix)
cnt_h = np.bincount(pix_idx, minlength=totalPix)

is_good = cnt_h > 0
real_map = np.zeros(totalPix)


real_map[is_good] = sum_h[is_good] / cnt_h[is_good]
      	

# fill the empty holes with the average so it doesn't break
real_map[~is_good] = np.mean(real_map[is_good])

# save min and max so the colours match on both graphs
min_c = np.min(real_map)
max_c = np.max(real_map)

print(len(real_map))

print(f"making the N={n} map... without interpolation")
healpix_map = hp.ud_grade(real_map, n)
print("doing interpolation...")
# formula for lmax is 3*n - 1
max_l = 3 * n - 1
# extract the waves
waves = hp.map2alm(healpix_map, lmax=max_l)
# put the waves back on the big canvas to make it smooth
smooth_map = hp.alm2map(waves, nside=bigN, lmax=max_l)


# draw the plots
print("plotting...")
plt.figure(figsize=(12, 10))

# top pic
hp.cartview(
    healpix_map, 
    sub=(2, 1, 1), 
    title=f"HEALPix Map N={n}",
    lonra=[-180, 180], latra=[-90, 90],
    rot=(-180, 0, 0), 
    flip='geo',
    cmap='gray', min=min_c, max=max_c
)

# bottom pic
hp.cartview(
    smooth_map, 
    sub=(2, 1, 2), 
    title=f"Interpolated Map N={n}",
    lonra=[-180, 180], latra=[-90, 90],
    rot=(-180,0, 0),
    flip='geo',
    cmap='gray', min=min_c, max=max_c
)

# make it fit
plt.tight_layout()
plt.show()

