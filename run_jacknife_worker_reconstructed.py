import sys
import time
import os
import numpy as np
from Corrfunc.theory import DD


start_time = time.time()


# ======================================================
# Configuration
# ======================================================

if len(sys.argv) < 2:
    raise ValueError(
        "Please provide a Jackknife index (0-124). "
        "Example: python run_jk.py 0"
    )

jk = int(sys.argv[1])

if jk < 0 or jk >= 125:
    raise ValueError(
        f"Jackknife index must be between 0 and 124, got {jk}"
    )

print(
    f"--- Running UNRECONSTRUCTED jackknife region {jk} ---",
    flush=True
)


boxsize = 2500.0
nthreads = 8

output_dir = (
    "/theory/home/rshinde/projects/jacknife/test9m/correct_workflow/")

rbins = np.arange(
    50.0,
    154.0,
    4.0
)
r = 0.5 * (rbins[:-1] + rbins[1:])

# ======================================================
# Pair-count functions
# ======================================================

def compute_DD_auto(pos):

    pos = np.mod(pos, boxsize)

    result = DD(
        periodic=True,
        autocorr=1,
        nthreads=nthreads,
        binfile=rbins,

        X1=pos[:, 0],
        Y1=pos[:, 1],
        Z1=pos[:, 2],

        boxsize=boxsize
    )

    return result["npairs"].astype(np.float64)


def compute_DD_cross(pos1, pos2):

    pos1 = np.mod(pos1, boxsize)
    pos2 = np.mod(pos2, boxsize)

    result = DD(
        periodic=True,
        autocorr=0,
        nthreads=nthreads,
        binfile=rbins,

        X1=pos1[:, 0],
        Y1=pos1[:, 1],
        Z1=pos1[:, 2],

        X2=pos2[:, 0],
        Y2=pos2[:, 1],
        Z2=pos2[:, 2],

        boxsize=boxsize
    )

    return result["npairs"].astype(np.float64)


# ======================================================
# Load catalogues
# ======================================================

print("Loading catalogues...", flush=True)

hod_positions_original = np.load(
    output_dir + "hod_positions_original.npy"
)

hod_original_cellid = np.load(
    output_dir + "hod_original_cellid.npy"
)


dec_positions_original = np.load(
    output_dir + "dec_positions_original.npy"
)

dec_original_cellid = np.load(
    output_dir + "dec_original_cellid.npy"
)


original_randoms = np.load(
    output_dir + "randoms_original.npy"
)

random_original_cellid = np.load(
    output_dir + "random_original_cellid.npy"
)


# ======================================================
# Apply jackknife mask
# ======================================================

print(
    f"Removing jackknife cell {jk}...",
    flush=True
)


hod_mask = (
    hod_original_cellid != jk
)

dec_mask = (
    dec_original_cellid != jk
)

rand_mask = (
    random_original_cellid != jk
)


hod_O = hod_positions_original[hod_mask]
dec_O = dec_positions_original[dec_mask]

R = original_randoms[rand_mask]


ND_hod = float(len(hod_O))
ND_dec = float(len(dec_O))
NR = float(len(R))


print(
    f"Remaining HOD galaxies : {int(ND_hod):,}",
    flush=True
)

print(
    f"Remaining DEC galaxies : {int(ND_dec):,}",
    flush=True
)

print(
    f"Remaining randoms      : {int(NR):,}",
    flush=True
)


# ======================================================
# Normalizations
# ======================================================

norm_DD_hod = ND_hod * (ND_hod - 1.0) / 2.0
norm_DD_dec = ND_dec * (ND_dec - 1.0) / 2.0

norm_RR = NR * (NR - 1.0) / 2.0

norm_DR_hod = ND_hod * NR
norm_DR_dec = ND_dec * NR


# ======================================================
# RANDOM-RANDOM
# ======================================================

print("Computing RR...", flush=True)

RR_raw = compute_DD_auto(R)

RR_norm = RR_raw / norm_RR


print(
    "RR_norm range:",
    RR_norm.min(),
    RR_norm.max(),
    flush=True
)


# ======================================================
# HOD
# ======================================================

print("\nComputing HOD...", flush=True)


DD_hod_raw = compute_DD_auto(hod_O)

DR_hod_raw = compute_DD_cross(
    hod_O,
    R
)


DD_hod_norm = DD_hod_raw / norm_DD_hod

DR_hod_norm = DR_hod_raw / norm_DR_hod


# ------------------------------------------------------
# Landy-Szalay
#
# xi = (DD - 2DR + RR) / RR
# ------------------------------------------------------

hod_xi = (
    DD_hod_norm
    - 2.0 * DR_hod_norm
    + RR_norm
) / RR_norm


# Also calculate 1 + xi explicitly
hod_one_plus_xi = 1.0 + hod_xi


print(
    "\nHOD diagnostics:",
    flush=True
)

print(
    "DD_norm range       :",
    DD_hod_norm.min(),
    DD_hod_norm.max(),
    flush=True
)

print(
    "DR_norm range       :",
    DR_hod_norm.min(),
    DR_hod_norm.max(),
    flush=True
)

print(
    "RR_norm range       :",
    RR_norm.min(),
    RR_norm.max(),
    flush=True
)

print(
    "xi range            :",
    hod_xi.min(),
    hod_xi.max(),
    flush=True
)

print(
    "1+xi range          :",
    hod_one_plus_xi.min(),
    hod_one_plus_xi.max(),
    flush=True
)


# ======================================================
# DEC HOD
# ======================================================

print("\nComputing DEC HOD...", flush=True)


DD_dec_raw = compute_DD_auto(dec_O)

DR_dec_raw = compute_DD_cross(
    dec_O,
    R
)


DD_dec_norm = DD_dec_raw / norm_DD_dec

DR_dec_norm = DR_dec_raw / norm_DR_dec


dec_xi = (
    DD_dec_norm
    - 2.0 * DR_dec_norm
    + RR_norm
) / RR_norm


dec_one_plus_xi = 1.0 + dec_xi


print(
    "\nDEC diagnostics:",
    flush=True
)

print(
    "DD_norm range       :",
    DD_dec_norm.min(),
    DD_dec_norm.max(),
    flush=True
)

print(
    "DR_norm range       :",
    DR_dec_norm.min(),
    DR_dec_norm.max(),
    flush=True
)

print(
    "RR_norm range       :",
    RR_norm.min(),
    RR_norm.max(),
    flush=True
)

print(
    "xi range            :",
    dec_xi.min(),
    dec_xi.max(),
    flush=True
)

print(
    "1+xi range          :",
    dec_one_plus_xi.min(),
    dec_one_plus_xi.max(),
    flush=True
)


# ======================================================
# Save
# ======================================================

hod_output_dir = output_dir + "hod_original/"
dec_output_dir = output_dir + "dec_original/"


os.makedirs(
    hod_output_dir,
    exist_ok=True
)

os.makedirs(
    dec_output_dir,
    exist_ok=True
)


hod_output = (
    hod_output_dir +
    f"xi_JK{jk:03d}.npy"
)

dec_output = (
    dec_output_dir +
    f"xi_JK{jk:03d}.npy"
)


np.save(
    hod_output,
    hod_xi
)

np.save(
    dec_output,
    dec_xi
)


# Also save 1+xi separately for diagnosis

np.save(
    hod_output_dir +
    f"one_plus_xi_JK{jk:03d}.npy",
    hod_one_plus_xi
)

np.save(
    dec_output_dir +
    f"one_plus_xi_JK{jk:03d}.npy",
    dec_one_plus_xi
)


# ======================================================
# Final summary
# ======================================================

print(
    "\n==========================================",
    flush=True
)

print(
    "FINAL RESULT",
    flush=True
)

print(
    "==========================================",
    flush=True
)

print(
    "HOD xi min/max:",
    hod_xi.min(),
    hod_xi.max(),
    flush=True
)

print(
    "DEC xi min/max:",
    dec_xi.min(),
    dec_xi.max(),
    flush=True
)

print(
    "\nSaved HOD:",
    hod_output,
    flush=True
)

print(
    "Saved DEC:",
    dec_output,
    flush=True
)

print(
    "\nRuntime:",
    f"{time.time() - start_time:.2f} seconds",
    flush=True
)