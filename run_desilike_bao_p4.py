import os
import numpy as np

from cosmoprimo import Cosmology

from desilike.theories.galaxy_clustering import (
    BAOPowerSpectrumTemplate,
    SimpleBAOWigglesTracerCorrelationFunctionMultipoles
)

from desilike.observables.galaxy_clustering import (
    TracerCorrelationFunctionMultipolesObservable
)

from desilike.likelihoods import ObservablesGaussianLikelihood
from desilike.profilers import MinuitProfiler


basedir = "/theory/home/rshinde/projects/jacknife/test90m/"

cases = [
    "hod_reconstructed",
    "dec_reconstructed",
    "hod_original",
    "dec_original"
]

z = 0.246

rbins = np.arange(50., 154., 4.)
s = 0.5 * (rbins[:-1] + rbins[1:])


# ------------------------------------------------------------
# Fiducial cosmology used for the BAO template
#
# q_parallel = H_fid r_d,fid / (H r_d)
# q_perp     = (D_M/r_d)/(D_M,fid/r_d,fid)
#
# alpha = (q_parallel q_perp²)^(1/3)
# ------------------------------------------------------------

omega_dm = 0.258909
omega_b = 0.048206
h = 0.6777

cosmo = Cosmology(
    engine="class",
    Omega_cdm=omega_dm,
    Omega_b=omega_b,
    h=h,
    n_s=0.96,
    sigma8=0.8228
)


DM = cosmo.comoving_radial_distance(z)
Hz = cosmo.hubble_function(z)
DV = (DM**2 * 299792.458 * z / Hz)**(1./3.)

print("COSMOLOGY")
print("h =", cosmo.h)
print("Omega_m =", omega_dm + omega_b)
print("rd =", cosmo.rs_drag)
print("DV/rd =", DV / cosmo.rs_drag)


results = []


for case in cases:

    print("\n===================================")
    print(case)
    print("===================================")

    folder = os.path.join(basedir, case)

    xi = np.load(os.path.join(folder, "xi_mean.npy"))
    cov = np.load(os.path.join(folder, "covariance.npy"))

    print("xi bins =", len(xi))
    print("cov =", cov.shape)

    template = BAOPowerSpectrumTemplate(
        z=z,
        fiducial=cosmo
    )

    theory = SimpleBAOWigglesTracerCorrelationFunctionMultipoles(
        s=s,
        ells=(0,),
        template=template
    )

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

    profiler = MinuitProfiler(
        likelihood,
        seed=42
    )

    profiles = profiler.maximize(
        niterations=10
    )

    bestfit = profiles.bestfit

    qpar = np.asarray(bestfit["qpar"]).flat[0]
    qper = np.asarray(bestfit["qper"]).flat[0]

    alpha = (qpar * qper**2)**(1./3.)

    print("qpar =", qpar)
    print("qper =", qper)
    print("alpha =", alpha)
    print("shift (%) =", (alpha - 1.) * 100.)

    np.save(
        os.path.join(folder, "bao_alpha.npy"),
        np.array([alpha])
    )

    bestfit.save(
        os.path.join(folder, "bao_bestfit.npy")
    )

    results.append([
        case,
        qpar,
        qper,
        alpha,
        (alpha - 1.) * 100.
    ])


print("\n================ SUMMARY ================")
print(f"{'Case':20s} {'qpar':>10s} {'qper':>10s} {'alpha':>10s}")

for case, qpar, qper, alpha, shift in results:
    print(f"{case:20s} {qpar:10.5f} {qper:10.5f} {alpha:10.5f}")

print("=========================================")