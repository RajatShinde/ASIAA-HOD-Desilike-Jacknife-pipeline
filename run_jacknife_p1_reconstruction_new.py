import time
import os
import numpy as np
from astropy.table import Table
from halotools.empirical_models import PrebuiltHodModelFactory
from halotools.sim_manager import UserSuppliedHaloCatalog
from pyrecon import PlaneParallelFFTReconstruction

start_time = time.time()

boxsize = 2500.0
cellsize = 500.0          # 5 x 5 x 5 jackknife cubes

Nsample = 9000000

output_dir = "/theory/home/rshinde/projects/jacknife/test9m/assembsat/"
os.makedirs(output_dir, exist_ok=True)

print("loading halocat")


# ========================================================
# Load halo catalogue
# ========================================================

halo_table = Table.read(
    "/scratch/data/rshinde/bigmdpl_reduced_z0246_rvir_vxyz_rs.hdf5"
)

halocat = UserSuppliedHaloCatalog(
    Lbox=2500.0,
    particle_mass=2.359e10,
    redshift=0.246,
    version_name="bigmdpl_rvir_vxyz_rs",
    **{col: halo_table[col] for col in halo_table.colnames}
)

del halo_table


# ========================================================
# Populate HOD
# ========================================================

print("Building HOD model...")

hod_model = PrebuiltHodModelFactory(
    "hearin15",
    redshift=0.246  )


hod_model.param_dict["scatter_model_param1"] = 0.4
hod_model.param_dict["mean_occupation_centrals_assembias_param1"] = 0.0
hod_model.param_dict["mean_occupation_satellites_assembias_param1"] = 0.0

hod_model.populate_mock(halocat, seed=42)

galaxies = hod_model.mock.galaxy_table

positions = np.vstack([
    galaxies["x"],
    galaxies["y"],
    galaxies["z"]
]).T

del galaxies


# ========================================================
# Downsample HOD
# ========================================================

print("Downsampling HOD to Nsample...")

rng = np.random.default_rng(seed=42)

idx = rng.choice(
    len(positions),
    size=Nsample,
    replace=False
)

positions = positions[idx]


# ========================================================
# Populate decHOD
# ========================================================

print("Building decHOD model...")

dec_model = PrebuiltHodModelFactory(
    "hearin15",
    redshift=0.246
)

dec_model.param_dict["scatter_model_param1"] = 0.4
dec_model.param_dict["mean_occupation_centrals_assembias_param1"] = 1.0
dec_model.param_dict["mean_occupation_satellites_assembias_param1"] = 1

dec_model.populate_mock(halocat, seed=42)

galaxies_dec = dec_model.mock.galaxy_table

positions_dec = np.vstack([
    galaxies_dec["x"],
    galaxies_dec["y"],
    galaxies_dec["z"]
]).T

del galaxies_dec


# ========================================================
# Downsample decHOD
# ========================================================

print("Downsampling decHOD to Nsample...")

rng = np.random.default_rng(seed=43)

idx = rng.choice(
    len(positions_dec),
    size=Nsample,
    replace=False
)

positions_dec = positions_dec[idx]


# ========================================================
# ORIGINAL HOD GALAXY JACKKNIFE CELL IDs
# ========================================================

print("Assigning jackknife IDs to ORIGINAL HOD galaxies...")

cell_x = (positions[:, 0] // cellsize).astype(np.int8)
cell_y = (positions[:, 1] // cellsize).astype(np.int8)
cell_z = (positions[:, 2] // cellsize).astype(np.int8)

hod_original_cellid = (
    cell_x
    + 5 * cell_y
    + 25 * cell_z
)


# ========================================================
# ORIGINAL decHOD GALAXY JACKKNIFE CELL IDs
# ========================================================

print("Assigning jackknife IDs to ORIGINAL decHOD galaxies...")

cell_x = (positions_dec[:, 0] // cellsize).astype(np.int8)
cell_y = (positions_dec[:, 1] // cellsize).astype(np.int8)
cell_z = (positions_dec[:, 2] // cellsize).astype(np.int8)

dec_original_cellid = (
    cell_x
    + 5 * cell_y
    + 25 * cell_z
)


# ========================================================
# ORIGINAL RANDOM CATALOGUE
# ========================================================

Nrand = 5*Nsample

print(f"Generating {Nrand} randoms...")

# Dedicated RNG so random catalogue is independent
# of HOD/decHOD downsampling.
rng_random = np.random.default_rng(seed=100)

randoms = rng_random.uniform(
    0.0,
    boxsize,
    size=(Nrand, 3)
)

# Permanent identity of every random
random_ids = np.arange(Nrand, dtype=np.int64)

print("Random catalogue generated.")
print("Number of randoms:", len(randoms))


# ========================================================
# ORIGINAL RANDOM JACKKNIFE CELL IDs
# ========================================================

print("Assigning jackknife IDs to ORIGINAL randoms...")

cell_x = (randoms[:, 0] // cellsize).astype(np.int8)
cell_y = (randoms[:, 1] // cellsize).astype(np.int8)
cell_z = (randoms[:, 2] // cellsize).astype(np.int8)

random_original_cellid = (
    cell_x
    + 5 * cell_y
    + 25 * cell_z
)

print(
    "Original random cell IDs range:",
    random_original_cellid.min(),
    random_original_cellid.max()
)


# ========================================================
# Reconstruction
# ========================================================

print("Running reconstruction...")

recon = PlaneParallelFFTReconstruction(
    f=0.8,
    bias=1.5,
    boxsize=boxsize,
    nmesh=256,
    boxcenter=1250.,
    los="z"
)

recon.assign_data(positions)
recon.assign_randoms(randoms)

recon.set_density_contrast()
recon.run()


# ========================================================
# HOD GALAXY SHIFTS
# ========================================================

print("Reading HOD galaxy shifts...")

s = recon.read_shifts(positions)

shift = np.linalg.norm(s, axis=1)

print("Galaxy shift mean   :", shift.mean(), flush=True)
print("Galaxy shift median :", np.median(shift), flush=True)
print("Galaxy shift max    :", shift.max(), flush=True)

displaced_positions = (positions - s) % boxsize


# ========================================================
# decHOD GALAXY SHIFTS
# ========================================================

print("Reading decHOD galaxy shifts...")

s_dec = recon.read_shifts(positions_dec)

shift_dec = np.linalg.norm(s_dec, axis=1)

print("decHOD shift mean   :", shift_dec.mean(), flush=True)
print("decHOD shift median :", np.median(shift_dec), flush=True)
print("decHOD shift max    :", shift_dec.max(), flush=True)

displaced_positions_dec = (
    positions_dec - s_dec
) % boxsize


# ========================================================
# RANDOM SHIFTS
# ========================================================

print("Reading random shifts...")

random_shifts = recon.read_shifts(randoms)

rshift = np.linalg.norm(random_shifts, axis=1)

print("Random shift mean   :", rshift.mean(), flush=True)
print("Random shift median :", np.median(rshift), flush=True)
print("Random shift max    :", rshift.max(), flush=True)

shifted_randoms = (
    randoms - random_shifts
) % boxsize


# ========================================================
# DISPLACED HOD GALAXY JACKKNIFE CELL IDs
# ========================================================

print("Assigning jackknife IDs to DISPLACED HOD galaxies...")

cell_x = (
    displaced_positions[:, 0] // cellsize
).astype(np.int8)

cell_y = (
    displaced_positions[:, 1] // cellsize
).astype(np.int8)

cell_z = (
    displaced_positions[:, 2] // cellsize
).astype(np.int8)

hod_displaced_cellid = (
    cell_x
    + 5 * cell_y
    + 25 * cell_z
)


# ========================================================
# DISPLACED decHOD GALAXY JACKKNIFE CELL IDs
# ========================================================

print("Assigning jackknife IDs to DISPLACED decHOD galaxies...")

cell_x = (
    displaced_positions_dec[:, 0] // cellsize
).astype(np.int8)

cell_y = (
    displaced_positions_dec[:, 1] // cellsize
).astype(np.int8)

cell_z = (
    displaced_positions_dec[:, 2] // cellsize
).astype(np.int8)

dec_displaced_cellid = (
    cell_x
    + 5 * cell_y
    + 25 * cell_z
)


# ========================================================
# SHIFTED RANDOM JACKKNIFE CELL IDs
# ========================================================

print("Assigning jackknife IDs to SHIFTED randoms...")

cell_x = (
    shifted_randoms[:, 0] // cellsize
).astype(np.int8)

cell_y = (
    shifted_randoms[:, 1] // cellsize
).astype(np.int8)

cell_z = (
    shifted_randoms[:, 2] // cellsize
).astype(np.int8)

random_shifted_cellid = (
    cell_x
    + 5 * cell_y
    + 25 * cell_z
)


# ========================================================
# SAVE
# ========================================================

print("Saving files...")


# --------------------------------------------------------
# HOD
# --------------------------------------------------------

np.save(
    output_dir + "hod_positions_original.npy",
    positions
)

np.save(
    output_dir + "hod_original_cellid.npy",
    hod_original_cellid
)

np.save(
    output_dir + "hod_positions_displaced.npy",
    displaced_positions
)

np.save(
    output_dir + "hod_displaced_cellid.npy",
    hod_displaced_cellid
)


# --------------------------------------------------------
# decHOD
# --------------------------------------------------------

np.save(
    output_dir + "dec_positions_original.npy",
    positions_dec
)

np.save(
    output_dir + "dec_original_cellid.npy",
    dec_original_cellid
)

np.save(
    output_dir + "dec_positions_displaced.npy",
    displaced_positions_dec
)

np.save(
    output_dir + "dec_displaced_cellid.npy",
    dec_displaced_cellid
)


# --------------------------------------------------------
# ORIGINAL RANDOMS
# --------------------------------------------------------

np.save(
    output_dir + "randoms_original.npy",
    randoms
)

np.save(
    output_dir + "random_ids.npy",
    random_ids
)

np.save(
    output_dir + "randoms_original_cellid.npy",
    random_original_cellid
)


# --------------------------------------------------------
# SHIFTED RANDOMS
# --------------------------------------------------------

np.save(
    output_dir + "hod_randoms_shifted.npy",
    shifted_randoms
)

np.save(
    output_dir + "randoms_shifted_cellid.npy",
    random_shifted_cellid
)


# ========================================================
# SUMMARY
# ========================================================

print("\nSaved files:")

print("\nHOD:")
print("  hod_positions_original.npy")
print("  hod_original_cellid.npy")
print("  hod_positions_displaced.npy")
print("  hod_displaced_cellid.npy")

print("\ndecHOD:")
print("  dec_positions_original.npy")
print("  dec_original_cellid.npy")
print("  dec_positions_displaced.npy")
print("  dec_displaced_cellid.npy")

print("\nOriginal randoms:")
print("  random_ids.npy")  ##tells which random point is it: 1 to 9m
print("  randoms_original.npy")
print("  randoms_original_cellid.npy")

print("\nShifted randoms:")
print("  hod_randoms_shifted.npy")
print("  randoms_shifted_cellid.npy")

print(f"\nFinished in {time.time()-start_time:.1f} seconds.")