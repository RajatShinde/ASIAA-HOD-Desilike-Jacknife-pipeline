import time
import os
import numpy as np

from Corrfunc.theory import DD


# ======================================================
# Configuration
# ======================================================

start_time = time.time()

boxsize = 2500.0

# Number of threads actually used by Corrfunc
nthreads = 8

output_dir = (
    "/theory/home/rshinde/projects/jacknife/test90m/"
)

rbins = np.arange(50.0, 154.0, 4.0)

Ncells = 125
nbins = len(rbins) - 1


print("==============================================")
print(" RR CELL-PAIR PRECOMPUTATION")
print("==============================================")
print(f"Number of cells : {Ncells}")
print(f"Number of bins  : {nbins}")
print(f"nthreads        : {nthreads}")
print(f"Total randoms   : loading...")
print()


# ======================================================
# Pair-count helper functions
# ======================================================

def compute_RR_auto(pos):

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


def compute_RR_cross(pos1, pos2):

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
# Load random catalogue
# ======================================================

print("Loading random catalogue...", flush=True)

randoms = np.load(
    output_dir + "randoms_original.npy"
)

random_cellid = np.load(
    output_dir + "randoms_original_cellid.npy"
)


# ======================================================
# Consistency checks
# ======================================================

if len(randoms) != len(random_cellid):
    raise ValueError(
        "Random positions and random cell IDs "
        "have different lengths."
    )

print(
    f"Total randoms : {len(randoms):,}",
    flush=True
)


unique_cells = np.unique(random_cellid)

print(
    f"Number of occupied cells : {len(unique_cells)}",
    flush=True
)

if len(unique_cells) != Ncells:
    raise ValueError(
        f"Expected {Ncells} occupied cells, "
        f"but found {len(unique_cells)}."
    )


# ======================================================
# Split random catalogue into cells
# ======================================================

print(
    "\nSplitting random catalogue by jackknife cell...",
    flush=True
)

randoms_by_cell = []

for cell in range(Ncells):

    mask = random_cellid == cell

    cell_randoms = randoms[mask]

    randoms_by_cell.append(cell_randoms)

    print(
        f"Cell {cell:03d}: "
        f"{len(cell_randoms):,} randoms",
        flush=True
    )


# ======================================================
# Allocate RR cell-pair matrix
# ======================================================

# RR_cellpairs[i, j, :]
#
# contains the raw RR pair counts between cell i and j.
#
# Only i <= j is populated.
#
# i == j:
#     autocorrelation within cell i
#
# i < j:
#     cross-correlation between cells i and j
#
# i > j:
#     remains zero and is NOT used.

RR_cellpairs = np.zeros(
    (Ncells, Ncells, nbins),
    dtype=np.float64
)


# ======================================================
# Compute unique cell pairs
# ======================================================

total_pairs = Ncells * (Ncells + 1) // 2

counter = 0

print(
    f"\nComputing {total_pairs:,} unique cell pairs...",
    flush=True
)

for i in range(Ncells):

    Ri = randoms_by_cell[i]

    for j in range(i, Ncells):

        Rj = randoms_by_cell[j]

        counter += 1

        print(
            f"\n[{counter}/{total_pairs}] "
            f"RR({i:03d},{j:03d})",
            flush=True
        )

        print(
            f"  N_i = {len(Ri):,}",
            flush=True
        )

        print(
            f"  N_j = {len(Rj):,}",
            flush=True
        )


        # --------------------------------------------------
        # Same cell
        # --------------------------------------------------

        if i == j:

            if len(Ri) < 2:

                RR = np.zeros(
                    nbins,
                    dtype=np.float64
                )

            else:

                RR = compute_RR_auto(Ri)


        # --------------------------------------------------
        # Different cells
        # --------------------------------------------------

        else:

            if len(Ri) == 0 or len(Rj) == 0:

                RR = np.zeros(
                    nbins,
                    dtype=np.float64
                )

            else:

                RR = compute_RR_cross(
                    Ri,
                    Rj
                )


        # --------------------------------------------------
        # Store
        # --------------------------------------------------

        RR_cellpairs[i, j, :] = RR


        print(
            f"  First bin = {RR[0]:.6e}",
            flush=True
        )


# ======================================================
# Save indexed RR matrix
# ======================================================

RR_file = (
    output_dir +
    "RR_cellpairs.npy"
)

np.save(
    RR_file,
    RR_cellpairs
)


# ======================================================
# Save binning information
# ======================================================

np.save(
    output_dir +
    "RR_cellpairs_rbins.npy",
    rbins
)


# ======================================================
# Construct full-box RR as verification
# ======================================================

RR_full = np.zeros(
    nbins,
    dtype=np.float64
)

for i in range(Ncells):

    for j in range(i, Ncells):

        RR_full += RR_cellpairs[i, j]


RR_full_file = (
    output_dir +
    "RR_raw_full_from_cellpairs.npy"
)

np.save(
    RR_full_file,
    RR_full
)


# ======================================================
# Summary
# ======================================================

print()
print("==============================================")
print(" RR PRECOMPUTATION COMPLETE")
print("==============================================")

print(
    f"RR matrix shape : {RR_cellpairs.shape}",
    flush=True
)

print(
    f"Saved indexed RR : {RR_file}",
    flush=True
)

print(
    f"Saved full RR    : {RR_full_file}",
    flush=True
)

print(
    f"Total runtime    : "
    f"{time.time() - start_time:.2f} seconds",
    flush=True
)