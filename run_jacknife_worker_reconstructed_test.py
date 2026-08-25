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
    raise ValueError("Please provide a Jackknife index (0-124). Example: python run_jk_recon.py 0")

jk = int(sys.argv[1])
if jk < 0 or jk >= 125:
    raise ValueError(f"Jackknife index must be between 0 and 124, got {jk}")

print(f"--- Running RECONSTRUCTED jackknife region {jk} ---", flush=True)

boxsize = 2500.0
nthreads = 8  # Set to your available CPU threads
output_dir = "/theory/home/rshinde/projects/jacknife/test9m/correct_workflow/"
rbins = np.arange(50.0, 154.0, 4.0)

# ======================================================
# Pair-count Helper Functions
# ======================================================
def compute_DD_auto(pos):
    """Auto pair count DD(r) or SS(r) for a single catalogue."""
    # Ensure positions lie within [0, boxsize) after reconstruction shifts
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
    """Cross pair count DS(r) between data and shifted random catalogues."""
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
# Load Reconstructed Catalogues and Spatial Cell IDs
# ======================================================
print("Loading reconstructed catalogues and cell IDs...", flush=True)

# Reconstructed / shifted catalogues
hod_positions_rec = np.load(output_dir + "hod_positions_displaced.npy")
hod_rec_cellid    = np.load(output_dir + "hod_displaced_cellid.npy")

dec_positions_rec = np.load(output_dir + "dec_positions_displaced.npy")
dec_rec_cellid    = np.load(output_dir + "dec_displaced_cellid.npy")

# Shifted randoms and cell IDs
hod_randoms_shifted    = np.load(output_dir + "hod_randoms_shifted.npy")
randoms_shifted_cellid = np.load(output_dir + "randoms_shifted_cellid.npy")

# ======================================================
# Apply Jackknife Mask (Omit region 'jk' for volume match)
# ======================================================
print(f"Applying jackknife mask: omitting region {jk}...", flush=True)
hod_mask  = (hod_rec_cellid != jk)
dec_mask  = (dec_rec_cellid != jk)
shift_mask = (randoms_shifted_cellid != jk)

hod_D_rec = hod_positions_rec[hod_mask]
dec_D_rec = dec_positions_rec[dec_mask]
S         = hod_randoms_shifted[shift_mask]

# Particle counts
ND_hod = float(len(hod_D_rec))
ND_dec = float(len(dec_D_rec))
NS     = float(len(S))

print(f"Remaining Reconstructed HOD galaxies : {int(ND_hod):,}", flush=True)
print(f"Remaining Reconstructed DEC galaxies : {int(ND_dec):,}", flush=True)
print(f"Remaining Shifted Randoms (S)        : {int(NS):,}", flush=True)

# ======================================================
# Normalization Denominators
# ======================================================
norm_DD_hod = ND_hod * (ND_hod - 1.0) / 2.0
norm_DD_dec = ND_dec * (ND_dec - 1.0) / 2.0
norm_SS     = NS * (NS - 1.0) / 2.0

norm_DS_hod = ND_hod * NS
norm_DS_dec = ND_dec * NS

# ======================================================
# Pair Counting & Calculation
# ======================================================

# Compute SS_norm for current Jackknife realization
print("Computing Shifted Randoms (SS) auto pairs...", flush=True)
SS_raw  = compute_DD_auto(S)
SS_norm = SS_raw / norm_SS

# 1. Reconstructed HOD
print("Computing Reconstructed HOD pairs and Landy-Szalay...", flush=True)
DD_hod_raw  = compute_DD_auto(hod_D_rec)
DS_hod_raw  = compute_DD_cross(hod_D_rec, S)

DD_hod_norm = DD_hod_raw / norm_DD_hod
DS_hod_norm = DS_hod_raw / norm_DS_hod

# Reconstructed Landy-Szalay Estimator: (DD - 2DS + SS) / SS
hod_xi_rec = (DD_hod_norm + SS_norm - 2.0 * DS_hod_norm) / SS_norm

# 2. Reconstructed decHOD
print("Computing Reconstructed DEC pairs and Landy-Szalay...", flush=True)
DD_dec_raw  = compute_DD_auto(dec_D_rec)
DS_dec_raw  = compute_DD_cross(dec_D_rec, S)

DD_dec_norm = DD_dec_raw / norm_DD_dec
DS_dec_norm = DS_dec_raw / norm_DS_dec

dec_xi_rec = (DD_dec_norm + SS_norm - 2.0 * DS_dec_norm) / SS_norm


print("Raw DD count:", DD_hod_raw[0])
print("Raw DR count:", SS_raw[0]) 

print(f"DD_norm mean: {np.mean(DD_hod_norm):.6f}")
print(f"DR_norm mean: {np.mean(DS_hod_norm):.6f}")
print(f"RR_norm mean: {np.mean(SS_norm):.6f}")

# ======================================================
# Save Output Files
# ======================================================
hod_output_dir = output_dir + "hod_reconstructed/"
dec_output_dir = output_dir + "dec_reconstructed/"

os.makedirs(hod_output_dir, exist_ok=True)
os.makedirs(dec_output_dir, exist_ok=True)

hod_output = hod_output_dir + f"xi_rec_JK{jk:03d}test.npy"
dec_output = dec_output_dir + f"xi_rec_JK{jk:03d}test.npy"

np.save(hod_output, hod_xi_rec)
np.save(dec_output, dec_xi_rec)

print("\n--- Execution Summary ---", flush=True)
print(f"Saved HOD Rec : {hod_output}", flush=True)
print(f"Saved DEC Rec : {dec_output}", flush=True)
print(f"Runtime       : {time.time() - start_time:.2f} seconds", flush=True)