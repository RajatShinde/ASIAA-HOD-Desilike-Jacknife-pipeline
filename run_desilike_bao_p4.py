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


basedir = "/theory/home/rshinde/projects/jacknife/test9m/correct_workflow/"

cases = [
    "hod_reconstructed_1",
    "dec_reconstructed_1",
    "hod_original_1",
    "dec_original_1"
]

z = 0.246

rbins = np.arange(50.,154.,4.)
s = 0.5*(rbins[:-1]+rbins[1:])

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

DV = (DM**2 * 299792.458*z/Hz)**(1./3.)

print("==============================")
print("COSMOLOGY")
print("==============================")
print("h =",cosmo.h)  ###h and Omega m here agree with BigMDPL
print("Omega_m =",omega_dm+omega_b)
print("rd =",cosmo.rs_drag)
print("DV/rd =",DV/cosmo.rs_drag)
results=[]

for case in cases:

    print("\n===================================")
    print(case)
    print("===================================")


    folder=os.path.join(basedir,case)

    xi=np.load(os.path.join(folder,"xi_mean.npy"))
    cov=np.load(os.path.join(folder,"covariance.npy"))

    print("xi bins =",len(xi))
    print("cov =",cov.shape)


    template=BAOPowerSpectrumTemplate(
        z=z,
        fiducial=cosmo
    )

    theory=SimpleBAOWigglesTracerCorrelationFunctionMultipoles(
        s=s,
        ells=(0,),
        template=template
    )

    observable=TracerCorrelationFunctionMultipolesObservable(
        data=xi,
        covariance=cov,
        theory=theory,
        s=s,
        ells=(0,)
    )

    likelihood=ObservablesGaussianLikelihood(
        observables=[observable]
    )

    profiler=MinuitProfiler(
        likelihood,
        seed=42
    )

    profiles=profiler.maximize(
        niterations=10
    )

    bestfit=profiles.bestfit

    qpar=np.asarray(bestfit["qpar"]).flat[0]
    qper=np.asarray(bestfit["qper"]).flat[0]

    alpha=(qpar*qper**2)**(1./3.)

    # ------------------------------------------------
    # Alpha error
    #
    # Use covariance stored in profiles
    # ------------------------------------------------

    pcov = profiles.covariance

    # convert covariance object to numpy
    C = np.array(pcov)

    names = [str(p) for p in pcov.params()]

    iqpar = names.index("qpar")
    iqper = names.index("qper")

    var_qpar = C[iqpar,iqpar]
    var_qper = C[iqper,iqper]
    cov_qpar_qper = C[iqpar,iqper]

    dalpha_dqpar = alpha/(3.*qpar)
    dalpha_dqper = 2.*alpha/(3.*qper)

    sigma_alpha=np.sqrt(
        dalpha_dqpar**2*var_qpar
        +
        dalpha_dqper**2*var_qper
        +
        2*dalpha_dqpar*dalpha_dqper*cov_qpar_qper
    )

    print("\nBAO RESULT")
    print("------------------------------")
    print("qpar =",qpar)
    print("qper =",qper)
    print(
        f"alpha = {alpha:.6f} ± {sigma_alpha:.6f}"
    )
    print(
        "shift (%) =",
        (alpha-1.)*100.
    )


    np.save(
        os.path.join(folder,"bao_alpha.npy"),
        np.array([alpha,sigma_alpha])
    )

    bestfit.save(
        os.path.join(folder,"bao_bestfit.npy")
    )

    results.append(
        [
            case,
            qpar,
            qper,
            alpha,
            sigma_alpha
        ]
    )


print("\n================ SUMMARY ================")

print(
    f"{'Case':20s} {'qpar':>10s} {'qper':>10s} {'alpha':>20s}"
)

for case,qpar,qper,alpha,sigma_alpha in results:

    print(
        f"{case:20s}"
        f"{qpar:10.5f}"
        f"{qper:10.5f}"
        f"{alpha:10.5f} ± {sigma_alpha:.5f}"
    )

print("=========================================")