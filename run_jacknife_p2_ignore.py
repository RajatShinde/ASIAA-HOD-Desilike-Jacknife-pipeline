import os
import time
import gc
import numpy as np
import pandas as pd

from Corrfunc.theory import xi, DD


start_time = time.time()

# --------------------------------------------------------
# Configuration
# --------------------------------------------------------

boxsize = 2500.0
nthreads = 8

output_dir = "/theory/home/rshinde/projects/jacknife/"

rbins = np.arange(50.0, 150.0 + 4.0, 4.0)

r = 0.5 * (rbins[1:] + rbins[:-1])

Njack = 125


# --------------------------------------------------------
# Load saved reconstruction products
# --------------------------------------------------------

print("Loading arrays...")

displaced_positions = np.load(
    output_dir + "hod_positions_displaced.npy"
)

shifted_randoms = np.load(
    output_dir + "hod_randoms_shifted.npy"
)


galaxy_cellid = np.load(
    output_dir + "hod_galaxy_cellid.npy"
)

random_cellid = np.load(
    output_dir + "hod_random_cellid.npy"
)


print("Number of galaxies :", len(displaced_positions))
print("Number of randoms  :", len(shifted_randoms))


# --------------------------------------------------------
# Helper functions
# --------------------------------------------------------

print('defining the correl functions')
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


    DD_counts = result['npairs']


    N1 = len(pos1)
    N2 = len(pos2)


    # periodic box RR

    shell_volume = (
        4*np.pi/3 *
        (rbins[1:]**3 - rbins[:-1]**3)
    )


    RR = (
        shell_volume /
        boxsize**3 *
        N1*N2
    )


    return DD_counts/RR - 1



# --------------------------------------------------------
# Jackknife loop
# --------------------------------------------------------

xi_jackknife = []


for jk in range(Njack):

    t0 = time.time()

    print(
        f"\nJackknife {jk+1}/{Njack}",
        flush=True
    )


    # Remove one cube

    gal_mask = galaxy_cellid != jk

    ran_mask = random_cellid != jk


    D_jk = displaced_positions[gal_mask]

    S_jk = shifted_randoms[ran_mask]


    print(
        " galaxies:",
        len(D_jk),
        " randoms:",
        len(S_jk)
    )


    # ---------------------------
    # DD
    # ---------------------------

    xi_DD = compute_xi_auto(D_jk)


    # ---------------------------
    # SS
    # ---------------------------

    xi_SS = compute_xi_auto(S_jk)


    # ---------------------------
    # DS
    # ---------------------------

    xi_DS = compute_xi_cross(
        D_jk,
        S_jk
    )


    # reconstruction estimator

    xi_rec = (
        xi_DD
        +
        xi_SS
        -
        2.0*xi_DS
    )


    xi_jackknife.append(xi_rec)


    print(
        f"done in {time.time()-t0:.1f}s",
        flush=True
    )


    del D_jk, S_jk
    gc.collect()



# --------------------------------------------------------
# Save
# --------------------------------------------------------

xi_jackknife = np.array(xi_jackknife)


print("\nFinal jackknife array:")
print(xi_jackknife.shape)


# shape:
# (125, 25)
# 125 jackknife samples
# 25 radial bins


np.save(
    output_dir + "xi_reconstructed_jackknife.npy",
    xi_jackknife
)


# also save csv

df = pd.DataFrame(
    xi_jackknife.T,
    columns=[
        f"JK_{i}"
        for i in range(Njack)
    ]
)

df.insert(
    0,
    "r_bin_center_Mpc_h",
    r
)


df.to_csv(
    output_dir + "xi_reconstructed_jackknife.csv",
    index=False
)


print("\nFinished")
print(
    "Total time:",
    time.time()-start_time,
    "seconds"
)