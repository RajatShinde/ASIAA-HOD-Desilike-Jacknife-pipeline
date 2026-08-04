##first script, does only reconstruction and saves ids and positions for later

import time
import numpy as np
from astropy.table import Table
from halotools.empirical_models import PrebuiltHodModelFactory
from halotools.sim_manager import UserSuppliedHaloCatalog
from pyrecon import PlaneParallelFFTReconstruction

start_time = time.time()

boxsize = 2500.0
cellsize = 500.0          # 5 x 5 x 5 jackknife cubes

Nsample = 9000000

output_dir = "/theory/home/rshinde/projects/jacknife/test90m/"
import os

os.makedirs(output_dir, exist_ok=True)


print('loading halocat')
# Load halo catalogue
halo_table = Table.read(
    "/scratch/data/rshinde/bigmdpl_reduced_z0246_rvir_vxyz_rs.hdf5"
)

halocat = UserSuppliedHaloCatalog(
    Lbox=2500.0,
    particle_mass=2.359e10,
    redshift=0.246,
    version_name='bigmdpl_rvir_vxyz_rs',
    **{col: halo_table[col] for col in halo_table.colnames}
)

del halo_table



# Populate HOD
print("Building HOD model...")

hod_model = PrebuiltHodModelFactory(
    'hearin15',
    redshift=0.246
)

hod_model.param_dict['scatter_model_param1'] = 0.4
hod_model.param_dict['mean_occupation_centrals_assembias_param1'] = 0.0
hod_model.param_dict['mean_occupation_satellites_assembias_param1'] = 0.0

hod_model.populate_mock(halocat, seed=42)

galaxies = hod_model.mock.galaxy_table

positions = np.vstack([
    galaxies['x'],
    galaxies['y'],
    galaxies['z']
]).T

del galaxies


# Downsample
print("Downsampling...to Nsample")

rng = np.random.default_rng(seed=42)

idx = rng.choice(
    len(positions),
    size=Nsample,
    replace=False
)

positions = positions[idx]


# Populate dec HOD
print("Building decHOD model...")

dec_model= PrebuiltHodModelFactory(
    'hearin15',
    redshift=0.246
)

dec_model.param_dict['scatter_model_param1'] = 0.4
dec_model.param_dict['mean_occupation_centrals_assembias_param1'] = 1.0
dec_model.param_dict['mean_occupation_satellites_assembias_param1'] = 0.2

dec_model.populate_mock(halocat, seed=42)

galaxies_dec =dec_model.mock.galaxy_table

positions_dec= np.vstack([
    galaxies_dec['x'],
    galaxies_dec['y'],
    galaxies_dec['z']
]).T

del galaxies_dec


# Downsample
print("Downsampling...to Nsample")

rng = np.random.default_rng(seed=43)

idx = rng.choice(
    len(positions_dec),
    size=Nsample,
    replace=False
)

positions_dec= positions_dec[idx]


# Random catalogue

Nrand = 10*Nsample

print(f"Generating {Nrand} randoms...")

randoms = rng.uniform(
    0.0,
    boxsize,
    size=(Nrand, 3)
)



# Reconstruction---------------------------------

print("Running reconstruction...")

recon = PlaneParallelFFTReconstruction(
    f=0.8,
    bias=1.5,
    boxsize=boxsize,
    nmesh=256,
    boxcenter=1250.,
    los='z'
)

recon.assign_data(positions)
recon.assign_randoms(randoms)

recon.set_density_contrast()
recon.run()



# Galaxy shifts
print("Reading galaxy shifts...")

s = recon.read_shifts(positions)

shift = np.linalg.norm(s, axis=1)

print("Galaxy shift mean   :", shift.mean(), flush=True)
print("Galaxy shift median :", np.median(shift), flush=True)
print("Galaxy shift max    :", shift.max(), flush=True)

displaced_positions = (positions - s) % boxsize


# ========================================================
# decHOD galaxy shifts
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



# Random shifts---------------------------------

print("Reading random shifts...")

random_shifts = recon.read_shifts(randoms)

rshift = np.linalg.norm(random_shifts, axis=1)

print("Random shift mean   :", rshift.mean(), flush=True)
print("Random shift median :", np.median(rshift), flush=True)
print("Random shift max    :", rshift.max(), flush=True)

shifted_randoms = (randoms - random_shifts) % boxsize




# Jackknife cube IDs for HOD
print("Assigning jackknife HOD IDs...")

cell_x = (displaced_positions[:,0] // cellsize).astype(np.int8)
cell_y = (displaced_positions[:,1] // cellsize).astype(np.int8)
cell_z = (displaced_positions[:,2] // cellsize).astype(np.int8)

galaxy_cellid = (
    cell_x +
    5 * cell_y +
    25 * cell_z
) # only possibilities are 0,1,2,3,4 for each of x,y,z, so cellid arrays contain integers from 0 to 124,

# ========================================================
# Jackknife cube IDs for decHOD
# ========================================================

print("Assigning decHOD jackknife IDs...")

cell_x = (
    displaced_positions_dec[:,0] // cellsize
).astype(np.int8)

cell_y = (
    displaced_positions_dec[:,1] // cellsize
).astype(np.int8)

cell_z = (
    displaced_positions_dec[:,2] // cellsize
).astype(np.int8)

galaxy_cellid_dec = (
    cell_x
    + 5 * cell_y
    + 25 * cell_z
)


#for eg, if gal x=1300 y=240 z=1820
#then cell_x=1300//500=2, cell_y=240//500=0, cell_z=1820//500=3 
# ie,m the galaxy is in cube (x2y0z3)-> 2+5*0+25*3=77

cell_x = (shifted_randoms[:,0] // cellsize).astype(np.int8)
cell_y = (shifted_randoms[:,1] // cellsize).astype(np.int8)
cell_z = (shifted_randoms[:,2] // cellsize).astype(np.int8)

random_cellid = (
    cell_x +
    5 * cell_y +
    25 * cell_z
)  #cellid arrays contain integers from 0 to 124,
#indicating which of the 5×5×5 jackknife cubes each galaxy or shifted random belongs to

# Save---------------------------------

print("Saving files...")

# HOD

np.save(
    output_dir + "hod_positions_original.npy",positions)

np.save(
    output_dir + "hod_positions_displaced.npy",    displaced_positions)

np.save(
    output_dir + "hod_galaxy_cellid.npy",galaxy_cellid)

# decHOD

np.save(output_dir + "dec_positions_original.npy",  positions_dec)

np.save(
    output_dir + "dec_positions_displaced.npy",    displaced_positions_dec)

np.save(  output_dir + "dec_galaxy_cellid.npy",    galaxy_cellid_dec)

# Shared reconstructed randoms

np.save(
    output_dir + "hod_randoms_shifted.npy",    shifted_randoms)

np.save(    output_dir + "hod_random_cellid.npy", random_cellid)

print(f"\nFinished in {time.time()-start_time:.1f} seconds.")