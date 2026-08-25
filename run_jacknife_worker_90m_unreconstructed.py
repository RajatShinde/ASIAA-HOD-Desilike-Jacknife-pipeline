import sys
import time
import os
import numpy as np

from Corrfunc.theory import DD
from Corrfunc.utils import convert_3d_counts_to_cf


# ======================================================
# Configuration
# ======================================================

start_time = time.time()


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
    "/theory/home/rshinde/projects/jacknife/test90m/"
)

rbins = np.arange(
    50.0,
    154.0,
    4.0
)

Ncells = 125

nbins = len(rbins) - 1


# ======================================================
# Pair-count helper functions
# ======================================================

def compute_DD_auto(pos):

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
# Load precomputed RR cell-pair matrix
# ======================================================

print(
    "\nLoading precomputed RR cell-pair matrix...",
    flush=True
)


RR_cellpairs = np.load(
    output_dir +
    "RR_cellpairs.npy"
)


expected_shape = (
    Ncells,
    Ncells,
    nbins
)


if RR_cellpairs.shape != expected_shape:

    raise ValueError(
        f"RR_cellpairs has shape "
        f"{RR_cellpairs.shape}, "
        f"but expected {expected_shape}."
    )


# ======================================================
# Construct RR for this jackknife realization
# ======================================================

print(
    f"\nConstructing RR for JK {jk}...",
    flush=True
)


RR_raw = np.zeros(
    nbins,
    dtype=np.float64
)


RR_pairs_used = 0


for i in range(Ncells):

    for j in range(i, Ncells):

        # --------------------------------------------------
        # Omit every pair involving the removed JK cell
        # --------------------------------------------------

        if i == jk or j == jk:

            continue


        RR_raw += RR_cellpairs[i, j]

        RR_pairs_used += 1


print(
    f"RR cell pairs used : {RR_pairs_used:,}",
    flush=True
)

print(
    "RR first bin       :",
    RR_raw[0],
    flush=True
)


# ======================================================
# Load catalogues and cell IDs
# ======================================================

print(
    "\nLoading original catalogues and cell IDs...",
    flush=True
)


# ------------------------------------------------------
# HOD
# ------------------------------------------------------

hod_positions_original = np.load(
    output_dir +
    "hod_positions_original.npy"
)

hod_original_cellid = np.load(
    output_dir +
    "hod_original_cellid.npy"
)


# ------------------------------------------------------
# DEC HOD
# ------------------------------------------------------

dec_positions_original = np.load(
    output_dir +
    "dec_positions_original.npy"
)

dec_original_cellid = np.load(
    output_dir +
    "dec_original_cellid.npy"
)


# ------------------------------------------------------
# Randoms
# ------------------------------------------------------

hod_randoms_original = np.load(
    output_dir +
    "randoms_original.npy"
)

randoms_original_cellid = np.load(
    output_dir +
    "randoms_original_cellid.npy"
)


# ======================================================
# Consistency checks
# ======================================================

if len(hod_positions_original) != len(hod_original_cellid):

    raise ValueError(
        "HOD positions and HOD cell IDs "
        "have different lengths."
    )


if len(dec_positions_original) != len(dec_original_cellid):

    raise ValueError(
        "DEC positions and DEC cell IDs "
        "have different lengths."
    )


if len(hod_randoms_original) != len(randoms_original_cellid):

    raise ValueError(
        "Original random positions and random cell IDs "
        "have different lengths."
    )


# ======================================================
# Apply jackknife mask
# ======================================================

print(
    f"\nApplying jackknife mask: omitting region {jk}...",
    flush=True
)


hod_mask = (
    hod_original_cellid != jk
)

dec_mask = (
    dec_original_cellid != jk
)

random_mask = (
    randoms_original_cellid != jk
)


hod_O = (
    hod_positions_original[hod_mask]
)

dec_O = (
    dec_positions_original[dec_mask]
)

R = (
    hod_randoms_original[random_mask]
)


ND_hod = len(hod_O)

ND_dec = len(dec_O)

NR = len(R)


print(
    f"Remaining HOD galaxies : {ND_hod:,}",
    flush=True
)

print(
    f"Remaining DEC galaxies : {ND_dec:,}",
    flush=True
)

print(
    f"Remaining Randoms      : {NR:,}",
    flush=True
)


# ======================================================
# HOD ORIGINAL
# ======================================================

print(
    "\nComputing HOD original pair counts...",
    flush=True
)


# ------------------------------------------------------
# DD
# ------------------------------------------------------

DD_hod_raw = compute_DD_auto(
    hod_O
)


# ------------------------------------------------------
# DR
# ------------------------------------------------------

DR_hod_raw = compute_DD_cross(
    hod_O,
    R
)


# ======================================================
# Landy-Szalay
# ======================================================

print(
    "Converting HOD counts to xi using Corrfunc...",
    flush=True
)


hod_xi_orig = convert_3d_counts_to_cf(

    ND1=ND_hod,
    ND2=ND_hod,

    NR1=NR,
    NR2=NR,

    D1D2=DD_hod_raw,

    D1R2=DR_hod_raw,
    D2R1=DR_hod_raw,

    R1R2=RR_raw,

    estimator="LS"
)


# ======================================================
# HOD diagnostics
# ======================================================

print(
    "\nHOD diagnostics:",
    flush=True
)


print(
    "Raw DD first bin :",
    DD_hod_raw[0],
    flush=True
)

print(
    "Raw DR first bin :",
    DR_hod_raw[0],
    flush=True
)

print(
    "Raw RR first bin :",
    RR_raw[0],
    flush=True
)

print(
    "DR/DD first bin  :",
    DR_hod_raw[0] / DD_hod_raw[0],
    flush=True
)


# ======================================================
# DEC HOD ORIGINAL
# ======================================================

print(
    "\nComputing DEC HOD original pair counts...",
    flush=True
)


# ------------------------------------------------------
# DD
# ------------------------------------------------------

DD_dec_raw = compute_DD_auto(
    dec_O
)


# ------------------------------------------------------
# DR
# ------------------------------------------------------

DR_dec_raw = compute_DD_cross(
    dec_O,
    R
)


# ======================================================
# Landy-Szalay
# ======================================================

print(
    "Converting DEC counts to xi using Corrfunc...",
    flush=True
)


dec_xi_orig = convert_3d_counts_to_cf(

    ND1=ND_dec,
    ND2=ND_dec,

    NR1=NR,
    NR2=NR,

    D1D2=DD_dec_raw,

    D1R2=DR_dec_raw,
    D2R1=DR_dec_raw,

    R1R2=RR_raw,

    estimator="LS"
)


# ======================================================
# Save outputs
# ======================================================

hod_output_dir = (
    output_dir +
    "hod_original/"
)

dec_output_dir = (
    output_dir +
    "dec_original/"
)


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
    hod_xi_orig
)

np.save(
    dec_output,
    dec_xi_orig
)


# ======================================================
# Summary
# ======================================================

print(
    "\n--- Execution Summary ---",
    flush=True
)

print(
    f"Saved HOD : {hod_output}",
    flush=True
)

print(
    f"Saved DEC : {dec_output}",
    flush=True
)

print(
    f"Runtime   : "
    f"{time.time() - start_time:.2f} seconds",
    flush=True
)


