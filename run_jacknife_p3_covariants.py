import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import os


output_dir = "/theory/home/rshinde/projects/jacknife/test9m/"


Njack = 125


rbins = np.arange(
    50.0,
    154.0,
    4.0
)

r = 0.5*(rbins[1:]+rbins[:-1])


# ======================================================
# Load all jackknife measurements
# ======================================================

xi_jk = []


for i in range(Njack):

    filename = (
        output_dir +
        f"xi_reconstructed_JK{i:03d}.npy"
    )

    xi_jk.append(
        np.load(filename)
    )


xi_jk = np.array(xi_jk)


print(
    "xi array shape:",
    xi_jk.shape
)


# ======================================================
# Mean correlation    ######IMPORTANT: This is the mean of the jackknife measurements, not the full sample measurement
# ======================================================

xi_mean = np.mean(
    xi_jk,
    axis=0
)

# ======================================================
# Covariance

delta = xi_jk - xi_mean

cov = (
    (Njack-1)/Njack
    *
    np.dot(
        delta.T,
        delta
    )
)


print(
    "Covariance shape:",
    cov.shape
)

# ======================================================
# Errors

errors = np.sqrt(
    np.diag(cov)
)


# ======================================================
# Inverse covariance
# Hartlap correction

Nbin = len(r)


hartlap = (
    Njack - Nbin - 2
) / (
    Njack - 1
)


cov_inv = np.linalg.inv(cov)

cov_inv_hartlap = (
    hartlap *
    cov_inv
)


print(
    "Hartlap factor (used as finite no. of jacknife realizations):",
    hartlap
)

# ======================================================
# Correlation matrix: added this extra for convenience, as it is often used in plotting and analysis
# ======================================================

diag = np.sqrt(np.diag(cov))

corr = cov / np.outer(diag, diag)

np.save(
    output_dir + "correlation_matrix.npy",
    corr
)

pd.DataFrame(corr).to_csv(
    output_dir + "correlation_matrix.csv",
    index=False
)

# Save
# ======================================================

np.save(
    output_dir +
    "xi_mean_reconstructed.npy",
    xi_mean
)


np.save(
    output_dir +
    "covariance.npy",
    cov
)


np.save(
    output_dir +
    "covariance_inverse.npy",
    cov_inv_hartlap
)

pd.DataFrame(
    {
        "r": r,
        "xi": xi_mean,
        "error": errors
    }
).to_csv(
    output_dir +
    "xi_mean_with_errors.csv",
    index=False
)

pd.DataFrame(
    cov
).to_csv(
    output_dir +
    "covariance.csv",
    index=False
)

##plotting and saving the correlation matrix

plt.figure(figsize=(7,6))

im = plt.imshow(
    corr,
    origin="lower",
    cmap="coolwarm",
    vmin=-1,
    vmax=1
)

plt.colorbar(im, label="Correlation")

plt.xticks(
    np.arange(len(r)),
    np.round(r).astype(int),
    rotation=90
)

plt.yticks(
    np.arange(len(r)),
    np.round(r).astype(int)
)

plt.xlabel(r"$r_j\ (h^{-1}{\rm Mpc})$")
plt.ylabel(r"$r_i\ (h^{-1}{\rm Mpc})$")

plt.title("Jackknife Correlation Matrix")

plt.tight_layout()

plt.savefig(
    output_dir + "correlation_matrix.png",
    dpi=300
)

plt.close()

print("Done.")