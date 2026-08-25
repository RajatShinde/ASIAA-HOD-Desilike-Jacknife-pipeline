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
    raise ValueError("Please provide a Jackknife index (0-124). Example: python run_jk.py 0")

jk = int(sys.argv[1])
if jk < 0 or jk >= 125:
    raise ValueError(f"Jackknife index must be between 0 and 124, got {jk}")

print(f"--- Running UNRECONSTRUCTED jackknife region {jk} ---", flush=True)

boxsize = 2500.0
nthreads = 8  # Set to your available CPU threads
output_dir = "/theory/home/rshinde/projects/jacknife/test9m/correct_workflow/"
rbins = np.arange(50.0, 154.0, 4.0)

# ======================================================
# Pair-count Helper Functions
# ======================================================
def compute_DD_auto(pos):
    """Auto pair count DD(r) for a single catalogue."""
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
    """Cross pair count DR(r) between two catalogues."""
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
# Load Precomputed RR_norm & Catalogues
# ======================================================
print("Loading precomputed full RR_norm...", flush=True)
RR_norm = np.load(output_dir + "RR_norm_full.npy")

print("Loading original catalogues and cell IDs...", flush=True)
hod_positions_original = np.load(output_dir + "hod_positions_original.npy")
hod_original_cellid   = np.load(output_dir + "hod_original_cellid.npy")

dec_positions_original = np.load(output_dir + "dec_positions_original.npy")
dec_original_cellid   = np.load(output_dir + "dec_original_cellid.npy")

original_randoms      = np.load(output_dir + "randoms_original.npy")
random_original_cellid = np.load(output_dir + "randoms_original_cellid.npy")

# ======================================================
# Apply Jackknife Mask (Omit region 'jk' for volume match)
# ======================================================
print(f"Applying jackknife mask: omitting region {jk}...", flush=True)
hod_mask  = (hod_original_cellid != jk)
dec_mask  = (dec_original_cellid != jk)
rand_mask = (random_original_cellid != jk)

hod_O = hod_positions_original[hod_mask]
dec_O = dec_positions_original[dec_mask]
R     = original_randoms[rand_mask]

# Particle counts
ND_hod = float(len(hod_O))
ND_dec = float(len(dec_O))
NR     = float(len(R))

print(f"Remaining HOD galaxies : {int(ND_hod):,}", flush=True)
print(f"Remaining DEC galaxies : {int(ND_dec):,}", flush=True)
print(f"Remaining Randoms      : {int(NR):,}", flush=True)

# Normalization denominators for DD and DR
norm_DD_hod = ND_hod * (ND_hod - 1.0) / 2.0
norm_DD_dec = ND_dec * (ND_dec - 1.0) / 2.0
#################################################??

norm_DR_hod = ND_hod * NR 
norm_DR_dec = ND_dec * NR 

#################################################
# ======================================================
# Pair Counting & Calculation
# ======================================================

# 1. HOD Original
print("Computing HOD original pairs and Landy-Szalay...", flush=True)
DD_hod_raw  = compute_DD_auto(hod_O)
DR_hod_raw  = compute_DD_cross(hod_O, R)

DD_hod_norm = DD_hod_raw / norm_DD_hod
DR_hod_norm = DR_hod_raw / norm_DR_hod

# Standard Landy-Szalay Estimator using precomputed RR_norm
hod_xi_orig = (DD_hod_norm + RR_norm - (2.0 * DR_hod_norm)) / RR_norm


print("Raw DD count:", DD_hod_raw[0])
print("Raw DR count:", DR_hod_raw[0]) 

print(f"DD_norm mean: {np.mean(DD_hod_norm):.6f}")
print(f"DR_norm mean: {np.mean(DR_hod_norm):.6f}")
print(f"RR_norm mean: {np.mean(RR_norm):.6f}")

# 2. decHOD Original
print("Computing decHOD original pairs and Landy-Szalay...", flush=True)
DD_dec_raw  = compute_DD_auto(dec_O)
DR_dec_raw  = compute_DD_cross(dec_O, R)

DD_dec_norm = DD_dec_raw / norm_DD_dec
DR_dec_norm = DR_dec_raw / norm_DR_dec

dec_xi_orig = (DD_dec_norm + RR_norm - 2.0 * DR_dec_norm) / RR_norm

# ======================================================
# Save Output Files
# ======================================================
hod_output_dir = output_dir + "hod_original/"
dec_output_dir = output_dir + "dec_original/"

os.makedirs(hod_output_dir, exist_ok=True)
os.makedirs(dec_output_dir, exist_ok=True)

hod_output = hod_output_dir + f"xi_JK{jk:03d}.npy"
dec_output = dec_output_dir + f"xi_JK{jk:03d}.npy"

np.save(hod_output, hod_xi_orig)
np.save(dec_output, dec_xi_orig)

print("\n--- Execution Summary ---", flush=True)
print(f"Saved HOD : {hod_output}", flush=True)
print(f"Saved DEC : {dec_output}", flush=True)
print(f"Runtime   : {time.time() - start_time:.2f} seconds", flush=True)