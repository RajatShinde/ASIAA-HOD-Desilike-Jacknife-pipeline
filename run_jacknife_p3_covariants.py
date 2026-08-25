import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


basedir = "/theory/home/rshinde/projects/jacknife/test9m/correct_workflow/"

cases = [
    "hod_reconstructed_1",
    "dec_reconstructed_1",
    "hod_original_1",
    "dec_original_1"
]

Njack = 125

rbins = np.arange(50.0, 154.0, 4.0)
r = 0.5 * (rbins[1:] + rbins[:-1])

Nbin = len(r)

hartlap = (Njack - Nbin - 2) / (Njack - 1)

print("Hartlap factor =", hartlap)


for case in cases:

    print("\n==============================")
    print(case)
    print("==============================")

    folder = os.path.join(basedir, case)

    # --------------------------------------------------
    # Load jackknife realizations
    # --------------------------------------------------

    xi_jk = np.array([
        np.load(os.path.join(folder, f"xi_JK{i:03d}.npy"))
        for i in range(Njack)
    ])

    print("xi shape =", xi_jk.shape)

    # --------------------------------------------------
    # Mean
    # --------------------------------------------------

    xi_mean = np.mean(xi_jk, axis=0)

    # --------------------------------------------------
    # Covariance
    # --------------------------------------------------

    delta = xi_jk - xi_mean

    cov = (Njack - 1) / Njack * delta.T @ delta

    errors = np.sqrt(np.diag(cov))

    cov_inv = hartlap * np.linalg.inv(cov)

    # --------------------------------------------------
    # Correlation matrix
    # --------------------------------------------------

    diag = np.sqrt(np.diag(cov))
    corr = cov / np.outer(diag, diag)

    # --------------------------------------------------
    # Save numpy
    # --------------------------------------------------

    np.save(os.path.join(folder, "xi_mean.npy"), xi_mean)
    np.save(os.path.join(folder, "covariance.npy"), cov)
    np.save(os.path.join(folder, "covariance_inverse.npy"), cov_inv)
    np.save(os.path.join(folder, "correlation_matrix.npy"), corr)

    # --------------------------------------------------
    # Save csv
    # --------------------------------------------------

    pd.DataFrame({
        "r": r,
        "xi": xi_mean,
        "error": errors
    }).to_csv(
        os.path.join(folder, "xi_mean_with_errors.csv"),
        index=False
    )

    pd.DataFrame(cov).to_csv(
        os.path.join(folder, "covariance.csv"),
        index=False
    )

    pd.DataFrame(corr).to_csv(
        os.path.join(folder, "correlation_matrix.csv"),
        index=False
    )

    # --------------------------------------------------
    # Correlation matrix plot
    # --------------------------------------------------

    plt.figure(figsize=(7, 6))

    im = plt.imshow(
        corr,
        origin="lower",
        cmap="coolwarm",
        vmin=-1,
        vmax=1
    )

    plt.colorbar(im, label="Correlation")

    plt.xticks(
        np.arange(Nbin),
        np.round(r).astype(int),
        rotation=90
    )

    plt.yticks(
        np.arange(Nbin),
        np.round(r).astype(int)
    )

    plt.xlabel(r"$r_j\ (h^{-1}\mathrm{Mpc})$")
    plt.ylabel(r"$r_i\ (h^{-1}\mathrm{Mpc})$")
    plt.title(case.replace("_", " ").title())

    plt.tight_layout()

    plt.savefig(
        os.path.join(folder, "correlation_matrix.png"),
        dpi=300
    )

    plt.close()

    print("Saved products to", folder)

print("\nFinished all four cases.")