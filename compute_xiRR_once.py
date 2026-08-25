import time
import numpy as np
from Corrfunc.theory import DD

start = time.time()

boxsize = 2500.0
nthreads = 10
output_dir = "/theory/home/rshinde/projects/jacknife/test9m/correct_workflow/"
rbins = np.arange(50.0, 154.0, 4.0)

print("Loading original random catalogue...", flush=True)
original_randoms = np.load(output_dir + "randoms_original.npy")
NR = float(len(original_randoms))
print(f"Number of randoms = {int(NR):,}", flush=True)

print("Computing RR auto pair counts...", flush=True)

# 1. Compute raw auto-pairs using DD() instead of xi()
results = DD(
    periodic=True,
    autocorr=1,
    nthreads=nthreads,
    binfile=rbins,
    X1=original_randoms[:, 0],
    Y1=original_randoms[:, 1],
    Z1=original_randoms[:, 2],
    boxsize=boxsize
)

RR_raw = results["npairs"].astype(np.float64)
outfile = output_dir + "RR_raw_full.npy"
np.save(outfile, RR_raw)

# 2. Convert raw pairs to normalized pair fraction RR_norm
norm_RR = NR * (NR - 1.0) / 2.0
RR_norm = RR_raw / norm_RR

outfile = output_dir + "RR_norm_full.npy"
np.save(outfile, RR_norm)

print(f"Saved normalized RR to {outfile}")
print(f"Finished in {time.time()-start:.1f} s")