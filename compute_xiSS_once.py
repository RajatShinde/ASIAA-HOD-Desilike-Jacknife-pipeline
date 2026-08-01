import time
import numpy as np
from Corrfunc.theory import xi

start = time.time()

boxsize = 2500.0
nthreads = 10

output_dir = "/theory/home/rshinde/projects/jacknife/test90m/"

rbins = np.arange(50.0, 154.0, 4.0)

print("Loading shifted random catalogue...")

shifted_randoms = np.load(
    output_dir + "hod_randoms_shifted.npy"
)

print(f"Number of randoms = {len(shifted_randoms):,}")

print("Computing xi_SS...")

xi_SS = xi(
    boxsize,
    nthreads,
    rbins,
    shifted_randoms[:,0],
    shifted_randoms[:,1],
    shifted_randoms[:,2]
)["xi"]

outfile = output_dir + "xi_SS_full.npy"

np.save(outfile, xi_SS)

print(f"Saved {outfile}")
print(f"Finished in {time.time()-start:.1f} s")