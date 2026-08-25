import sys
import time
import os
import numpy as np

from Corrfunc.theory import DD
from Corrfunc.utils import convert_3d_counts_to_cf

start_time = time.time()

# ======================================================
# Configuration
# ======================================================

if len(sys.argv) < 2:
    raise ValueError(
        "Please provide a Jackknife index (0-124). "
        "Example: python run_jk_rec.py 0"
    )

jk = int(sys.argv[1])

if jk < 0 or jk >= 125:
    raise ValueError(
        f"Jackknife index must be between 0 and 124, got {jk}"
    )

print(
    f"--- Running RECONSTRUCTED jackknife region {jk} ---",
    flush=True
)

boxsize = 2500.0
nthreads = 8

output_dir = (
    "/theory/home/rshinde/projects/jacknife/test9m/assembsat/"
)

rbins = np.arange(50.0, 154.0, 4.0)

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
# Load reconstructed catalogues
# ======================================================

print(
    "Loading reconstructed catalogues and cell IDs...",
    flush=True
)

# ------------------------------------------------------
# HOD displaced
# ------------------------------------------------------

hod_positions_displaced = np.load(
    output_dir + "hod_positions_displaced.npy"
)

hod_displaced_cellid = np.load(
    output_dir + "hod_displaced_cellid.npy"
)

# ------------------------------------------------------
# DEC HOD displaced
# ------------------------------------------------------

dec_positions_displaced = np.load(
    output_dir + "dec_positions_displaced.npy"
)

dec_displaced_cellid = np.load(
    output_dir + "dec_displaced_cellid.npy"
)

# ------------------------------------------------------
# Shifted randoms
# ------------------------------------------------------

shifted_randoms = np.load(
    output_dir + "hod_randoms_shifted.npy"
)

randoms_shifted_cellid = np.load(
    output_dir + "randoms_shifted_cellid.npy"
)

# ======================================================
# Basic consistency checks
# ======================================================

if len(hod_positions_displaced) != len(hod_displaced_cellid):
    raise ValueError(
        "HOD displaced positions and cell IDs have different lengths."
    )

if len(dec_positions_displaced) != len(dec_displaced_cellid):
    raise ValueError(
        "DEC displaced positions and cell IDs have different lengths."
    )

if len(shifted_randoms) != len(randoms_shifted_cellid):
    raise ValueError(
        "Shifted random positions and shifted-random cell IDs "
        "have different lengths."
    )

# ======================================================
# Apply jackknife masks
# ======================================================

print(
    f"Applying jackknife mask: omitting region {jk}...",
    flush=True
)

hod_mask = (
    hod_displaced_cellid != jk
)

dec_mask = (
    dec_displaced_cellid != jk
)

random_mask = (
    randoms_shifted_cellid != jk
)

# ------------------------------------------------------
# JK catalogues
# ------------------------------------------------------

D_hod = hod_positions_displaced[hod_mask]

D_dec = dec_positions_displaced[dec_mask]

S = shifted_randoms[random_mask]

ND_hod = len(D_hod)
ND_dec = len(D_dec)
NS = len(S)

print(
    f"Remaining HOD galaxies     : {ND_hod:,}",
    flush=True
)

print(
    f"Remaining DEC galaxies     : {ND_dec:,}",
    flush=True
)

print(
    f"Remaining shifted randoms  : {NS:,}",
    flush=True
)

# ======================================================
# HOD RECONSTRUCTED
# ======================================================

print(
    "\nComputing HOD reconstructed pair counts...",
    flush=True
)

# ------------------------------------------------------
# DD
# ------------------------------------------------------

print(
    "Computing DD...",
    flush=True
)

DD_hod_raw = compute_DD_auto(D_hod)

# ------------------------------------------------------
# SS
# ------------------------------------------------------

print(
    "Computing SS...",
    flush=True
)

SS_hod_raw = compute_DD_auto(S)

# ------------------------------------------------------
# DS
# ------------------------------------------------------

print(
    "Computing DS...",
    flush=True
)

DS_hod_raw = compute_DD_cross(
    D_hod,
    S
)

# ======================================================
# Convert pair counts to xi
# ======================================================

print(
    "Converting HOD pair counts to xi using Corrfunc...",
    flush=True
)

hod_xi_rec = convert_3d_counts_to_cf(
    ND1=ND_hod,
    ND2=ND_hod,

    NR1=NS,
    NR2=NS,

    D1D2=DD_hod_raw,

    D1R2=DS_hod_raw,
    D2R1=DS_hod_raw,

    R1R2=SS_hod_raw,

    estimator="LS"
)

# ======================================================
# HOD diagnostics
# ======================================================

print(
    "\nHOD reconstructed diagnostics:",
    flush=True
)

print(
    "Raw DD first bin :",
    DD_hod_raw[0],
    flush=True
)

print(
    "Raw SS first bin :",
    SS_hod_raw[0],
    flush=True
)

print(
    "Raw DS first bin :",
    DS_hod_raw[0],
    flush=True
)

print(
    "xi_rec first bin :",
    hod_xi_rec[0],
    flush=True
)

# ======================================================
# DEC HOD RECONSTRUCTED
# ======================================================

print(
    "\nComputing DEC HOD reconstructed pair counts...",
    flush=True
)

# ------------------------------------------------------
# DD
# ------------------------------------------------------

print(
    "Computing DEC DD...",
    flush=True
)

DD_dec_raw = compute_DD_auto(D_dec)

# ------------------------------------------------------
# DS
# ------------------------------------------------------

print(
    "Computing DEC DS...",
    flush=True
)

DS_dec_raw = compute_DD_cross(
    D_dec,
    S
)

# ------------------------------------------------------
# SS
#
# Same shifted-random catalogue, so reuse SS_hod_raw.
# ------------------------------------------------------

print(
    "Reusing shifted-random SS counts for DEC...",
    flush=True
)

# ======================================================
# Convert DEC pair counts to xi
# ======================================================

print(
    "Converting DEC pair counts to xi using Corrfunc...",
    flush=True
)

dec_xi_rec = convert_3d_counts_to_cf(
    ND1=ND_dec,
    ND2=ND_dec,

    NR1=NS,
    NR2=NS,

    D1D2=DD_dec_raw,

    D1R2=DS_dec_raw,
    D2R1=DS_dec_raw,

    R1R2=SS_hod_raw,

    estimator="LS"
)

# ======================================================
# DEC diagnostics
# ======================================================

print(
    "\nDEC reconstructed diagnostics:",
    flush=True
)

print(
    "Raw DD first bin :",
    DD_dec_raw[0],
    flush=True
)

print(
    "Raw SS first bin :",
    SS_hod_raw[0],
    flush=True
)

print(
    "Raw DS first bin :",
    DS_dec_raw[0],
    flush=True
)

print(
    "xi_rec first bin :",
    dec_xi_rec[0],
    flush=True
)

# ======================================================
# Save outputs
# ======================================================

hod_output_dir = (
    output_dir + "hod_reconstructed/"
)

dec_output_dir = (
    output_dir + "dec_reconstructed/"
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
    hod_xi_rec
)

np.save(
    dec_output,
    dec_xi_rec
)

# ======================================================
# Summary
# ======================================================

print(
    "\n--- Execution Summary ---",
    flush=True
)

print(
    f"Saved HOD reconstructed : {hod_output}",
    flush=True
)

print(
    f"Saved DEC reconstructed : {dec_output}",
    flush=True
)

print(
    f"Runtime : {time.time() - start_time:.2f} seconds",
    flush=True
)