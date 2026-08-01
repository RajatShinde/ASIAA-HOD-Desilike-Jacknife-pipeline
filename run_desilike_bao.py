import numpy as np

from desilike.theories.galaxy_clustering import (
    BAOPowerSpectrumTemplate,
    SimpleBAOWigglesTracerCorrelationFunctionMultipoles
)

from desilike.observables.galaxy_clustering import (
    TracerCorrelationFunctionMultipolesObservable
)

from desilike.likelihoods import (
    ObservablesGaussianLikelihood
)

from desilike.profilers import MinuitProfiler


# =====================================================
# 1. Load reconstructed BAO measurement
# =====================================================

basedir = "/theory/home/rshinde/projects/jacknife/test9m/"


xi = np.load(
    basedir + "xi_mean_reconstructed.npy"
)

cov = np.load(
    basedir + "covariance.npy"
)


rbins = np.arange(
    50.,
    154.,
    4.
)

s = 0.5*(rbins[1:] + rbins[:-1])


print("Data shape:", xi.shape)
print("Covariance shape:", cov.shape)



# =====================================================
# 2. BAO theory model
# =====================================================

template = BAOPowerSpectrumTemplate(
    z=0.246
)


theory = SimpleBAOWigglesTracerCorrelationFunctionMultipoles(
    s=s,
    ells=(0,),
    template=template
)



# =====================================================
# 3. Observable
# =====================================================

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



print("\nParameters before fixing:")
for p in likelihood.varied_params:
    print(p)



# =====================================================
# 4. Force isotropic BAO dilation
# =====================================================

# Remove AP anisotropy:
# qpar = qper = qiso

params = theory.init.params


if 'qpar' in params:
    params['qpar'].update(
        derived='qiso'
    )

if 'qper' in params:
    params['qper'].update(
        derived='qiso'
    )


print("\nParameters after isotropic constraint:")

for p in likelihood.varied_params:
    print(p)



# =====================================================
# 5. Fit
# =====================================================


profiler = MinuitProfiler(
    likelihood,
    seed=42
)


profiles = profiler.maximize(
    niterations=3
)


bestfit = profiles.bestfit



# =====================================================
# 6. Output alpha
# =====================================================


print("\n==============================")
print(" BAO FIT RESULT")
print("==============================")



if 'qiso' in bestfit:

    alpha = np.atleast_1d(
        bestfit['qiso'].value
    )[0]


elif 'qpar' in bestfit:

    qpar = np.atleast_1d(
        bestfit['qpar'].value
    )[0]

    qper = np.atleast_1d(
        bestfit['qper'].value
    )[0]

    alpha = (
        qpar*qper*qper
    )**(1/3)



else:
    raise RuntimeError(
        "No BAO dilation parameter found"
    )



print(
    f"\nalpha = {alpha:.6f}"
)


print(
    f"BAO shift = {(alpha-1)*100:.3f}%"
)



# =====================================================
# 7. Save
# =====================================================


bestfit.save(
    basedir + "bao_iso_bestfit.npy"
)

print("\nSaved best-fit.")