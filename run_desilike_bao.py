import numpy as np

from cosmoprimo import Cosmology
from desilike.theories.galaxy_clustering import (
    BAOPowerSpectrumTemplate,
    SimpleBAOWigglesTracerCorrelationFunctionMultipoles
)
from desilike.observables.galaxy_clustering import (
    TracerCorrelationFunctionMultipolesObservable)
from desilike.likelihoods import ObservablesGaussianLikelihood
from desilike.profilers import MinuitProfiler

# Input BAO measurement

basedir = "/theory/home/rshinde/projects/jacknife/test9m/"
z = 0.246

xi = np.load(basedir + "xi_mean_reconstructed.npy")
cov = np.load(basedir + "covariance.npy")

# correlation function bins
rbins = np.arange(50., 154., 4.)
s = 0.5 * (rbins[:-1] + rbins[1:])


print("DATA")
print("xi bins =", len(xi))
print("cov =", cov.shape)



# ------------------------------------------------------------
# Fiducial cosmology used by BAO template
# BAO fitting measures dilation relative to this cosmology:
#
# q_parallel = H_fid(z) * r_d,fid / [H(z) * r_d]
#
# q_perp     = [D_M(z)/r_d] / [D_M,fid(z)/r_d,fid]
#
# alpha_iso = (q_parallel * q_perp^2)^(1/3)
#
# alpha = 1 means recovered BAO scale matches fiducial
# ------------------------------------------------------------

omega_dm=0.26   ##0.2589 bigmdpl
omega_b=0.048206
h=0.1777

cosmo = Cosmology(
    engine="class",
    Omega_cdm=omega_dm,   
    Omega_b= omega_b,
    h=h,
    n_s=0.96,
    sigma8=0.8228
)


DM = cosmo.comoving_radial_distance(z)
Hz = cosmo.hubble_function(z)

# Volume averaged BAO distance:
#
# D_V(z) = [ D_M(z)^2 * c*z/H(z) ]^(1/3)

DV = (DM**2 * 299792.458*z / Hz)**(1/3)


print("\nCOSMOLOGY")
print("h =", cosmo.h)
print("Omega_m =", omega_dm+omega_b)
print("rd =", cosmo.rs_drag)
print("DV/rd =", DV / cosmo.rs_drag)

# BAO model
#
# Uses linear BAO wiggle template generated for the chosen
# fiducial cosmology.
# ------------------------------------------------------------



template = BAOPowerSpectrumTemplate(
    z=z,
    fiducial=cosmo
)


theory = SimpleBAOWigglesTracerCorrelationFunctionMultipoles(
    s=s,
    ells=(0,), #this is just monopole
    template=template
)


# ------------------------------------------------------------
# Likelihood:
#
# chi2 = (xi_data - xi_model)^T C^-1 (xi_data - xi_model)
#
# where C is jackknife covariance matrix
# ------------------------------------------------------------

observable = TracerCorrelationFunctionMultipolesObservable(
    data=xi,
    covariance=cov,
    theory=theory,
    s=s,
    ells=(0,)
)


likelihood = ObservablesGaussianLikelihood(
    observables=[observable]
)


print("\nPARAMETERS")
for p in likelihood.varied_params:
    print(p)


# ------------------------------------------------------------
# Minimize chi2 / maximize likelihood
# ------------------------------------------------------------

profiler = MinuitProfiler( 
    likelihood,
    seed=42
)

profiles = profiler.maximize(
    niterations=10
)

bestfit = profiles.bestfit


# ------------------------------------------------------------
# Extract BAO dilation
#
# q_parallel and q_perp describe anisotropic shifts.
# Convert to isotropic BAO scale:
#
# alpha = (q_parallel * q_perp^2)^(1/3)
# ------------------------------------------------------------

qpar = np.asarray(bestfit["qpar"]).flat[0]
qper = np.asarray(bestfit["qper"]).flat[0]

alpha = (qpar * qper**2)**(1/3)   ###alpha definition


print("\nBAO")
print("qpar =", qpar)
print("qper =", qper)
print("alpha =", alpha)
print("shift (%) =", (alpha - 1)*100)


np.save(
    basedir + "bao_alpha_extreme.npy",
    np.array([alpha])
)