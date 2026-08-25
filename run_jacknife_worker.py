## computing one jacknife realization- argument taken from script

import sys
import time
import gc
import numpy as np

from Corrfunc.theory import xi, DD


start_time = time.time()


# ======================================================
# Configuration
# ======================================================

jk = int(sys.argv[1])

if jk < 0 or jk >= 125:
    raise ValueError(
        f"Jackknife index must be between 0 and 124, got {jk}"
    )

print(f"Running jackknife region {jk}", flush=True)


boxsize = 2500.0
nthreads = 2

output_dir = "/theory/home/rshinde/projects/jacknife/test9m/correct_cosmology/"


rbins = np.arange(
    50.0,
    154.0,
    4.0
)


# ======================================================
# Load reconstruction products
# ======================================================

print("Loading arrays...", flush=True)


displaced_positions = np.load(
    output_dir +
    "hod_positions_displaced.npy"
)

dec_displaced_positions = np.load(
    output_dir +
    "dec_positions_displaced.npy"
)


hod_positions_original = np.load(
    output_dir +
    "hod_positions_original.npy"
)

dec_positions_original = np.load(
    output_dir +
    "dec_positions_original.npy"
)

#########
shifted_randoms = np.load(
    output_dir +
    "hod_randoms_shifted.npy"
)


random_cellid = np.load(
    output_dir +
    "hod_random_cellid.npy"
)


# Load precomputed xi_SS
xi_SS = np.load(
    output_dir +
    "xi_SS_full.npy"
)

##########
galaxy_cellid = np.load(
    output_dir +
    "hod_galaxy_cellid.npy"
)

dec_galaxy_cellid = np.load(
    output_dir +
    "dec_galaxy_cellid.npy"
)

####################################################3



print(
    "Total galaxies:",
    len(displaced_positions),
    flush=True
)

print(
    "Total randoms:",
    len(shifted_randoms),
    flush=True
)

# ======================================================
# Correlation functions
# ======================================================

def compute_xi_auto(pos):

    result = xi(
        boxsize,
        nthreads,
        rbins,
        pos[:,0],
        pos[:,1],
        pos[:,2]
    )

    return result['xi']



def compute_xi_cross(pos1, pos2):

    result = DD(
        autocorr=0,
        nthreads=nthreads,
        binfile=rbins,

        X1=pos1[:,0],
        Y1=pos1[:,1],
        Z1=pos1[:,2],

        X2=pos2[:,0],
        Y2=pos2[:,1],
        Z2=pos2[:,2],

        boxsize=boxsize
    )


    npairs = result['npairs']


    N1 = len(pos1)
    N2 = len(pos2)


    shell_volume = (
        4*np.pi/3 *
        (rbins[1:]**3-rbins[:-1]**3)
    )


    RR = (
        shell_volume /
        boxsize**3 *
        N1*N2
    )


    return npairs/RR - 1



# ======================================================
# Remove one jackknife region
# ======================================================

print(f"Removing cell {jk}", flush=True)

hod_mask = galaxy_cellid != jk
dec_mask = dec_galaxy_cellid != jk
rand_mask = random_cellid != jk


# reconstructed catalogues

hod_D = displaced_positions[hod_mask]
dec_D = dec_displaced_positions[dec_mask]

# original catalogues

hod_O = hod_positions_original[hod_mask]
dec_O = dec_positions_original[dec_mask]

# shifted randoms

S = shifted_randoms[rand_mask]


print("Remaining HOD galaxies :", len(hod_D), flush=True)
print("Remaining DEC galaxies :", len(dec_D), flush=True)
print("Remaining randoms      :", len(S), flush=True)


# ======================================================
# HOD reconstructed
# ======================================================

print("HOD reconstructed...", flush=True)

hod_xi_DD = compute_xi_auto(hod_D)
hod_xi_DS = compute_xi_cross(hod_D, S)

hod_xi_rec = hod_xi_DD + xi_SS - 2.0 * hod_xi_DS


# ======================================================
# DEC reconstructed
# ======================================================

print("DEC reconstructed...", flush=True)

dec_xi_DD = compute_xi_auto(dec_D)
dec_xi_DS = compute_xi_cross(dec_D, S)

dec_xi_rec = dec_xi_DD + xi_SS - 2.0 * dec_xi_DS


# ======================================================
# Original (no reconstruction)
# ======================================================

print("HOD original...", flush=True)
hod_xi_orig = compute_xi_auto(hod_O)

print("DEC original...", flush=True)
dec_xi_orig = compute_xi_auto(dec_O)


# ======================================================
# Save
# ======================================================

np.save(
    output_dir + "hod_reconstructed/" +
    f"xi_JK{jk:03d}.npy",
    hod_xi_rec
)

np.save(
    output_dir + "dec_reconstructed/" +
    f"xi_JK{jk:03d}.npy",
    dec_xi_rec
)

np.save(
    output_dir + "hod_original/" +
    f"xi_JK{jk:03d}.npy",
    hod_xi_orig
)

np.save(
    output_dir + "dec_original/" +
    f"xi_JK{jk:03d}.npy",
    dec_xi_orig
)


print("\nSaved")
print(output_dir + "hod_reconstructed/" + f"xi_JK{jk:03d}.npy")
print(output_dir + "dec_reconstructed/" + f"xi_JK{jk:03d}.npy")
print(output_dir + "hod_original/" + f"xi_JK{jk:03d}.npy")
print(output_dir + "dec_original/" + f"xi_JK{jk:03d}.npy")

print(
    "\nRuntime:",
    time.time() - start_time,
    "seconds",
    flush=True
)