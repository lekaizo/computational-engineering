"""Convergence study for 1D diffusion with a discontinuous coefficient.
Compare arithmetic and weighted harmonic interface means on nonuniform
cell-centered finite-volume meshes. Dependencies: numpy, matplotlib.
"""

import numpy as np
import matplotlib.pyplot as plt

# Problem parameters
alpha = 0.4
beta_m = 4.0
beta_p = 1.0
gamma = 10.0
mu = (alpha * (1 - alpha) * (beta_m - beta_p)
      / (alpha * beta_p + (1 - alpha) * beta_m))


def solution_exacte(x):
    """Exact piecewise solution with homogeneous Dirichlet conditions."""
    u1 = gamma / (2 * beta_m) * x * (1 + mu - x)
    u2 = gamma / (2 * beta_p) * (1 - x) * (x - mu)
    return np.where(x <= alpha, u1, u2)


def volumes_finis(N, moyenne):
    """Solve the discrete flux balances and return h and both errors."""
    k = 2 * N // 5

    # Nonuniform mesh and off-center control-volume points
    hi = np.tile([0.75, 1.25], N // 2) / N
    interfaces = np.r_[0, np.cumsum(hi)]
    interfaces[k] = alpha
    interfaces[-1] = 1.0
    theta = np.where(np.arange(N) < k, 0.25, 0.70)
    centres = interfaces[:-1] + theta * np.diff(interfaces)
    x = np.r_[0, centres, 1]
    d = np.diff(x)
    h = np.max(d)

    # Face diffusion coefficients and discrete resistances
    beta = np.where(np.arange(N + 1) < k, beta_m, beta_p)
    R = d / beta

    if moyenne == "harmonique":
        h_m = alpha - x[k]
        h_p = x[k + 1] - alpha
        R[k] = h_m / beta_m + h_p / beta_p
    else:
        beta_a = (beta_m + beta_p) / 2
        R[k] = d[k] / beta_a

    # Conservative flux solution, followed by cumulative integration
    Q = gamma * interfaces
    F0 = -np.sum(R * Q) / np.sum(R)
    F = F0 + Q
    u = np.r_[0, np.cumsum(-R * F)]
    u[-1] = 0

    e = solution_exacte(x) - u
    erreur_inf = np.max(np.abs(e))
    erreur_H1 = np.sqrt(np.sum(np.diff(e)**2 / d))
    return h, erreur_inf, erreur_H1


# Successive mesh refinements and observed convergence rates
N_values = 40 * 2**np.arange(8)
resultats = {}

for moyenne in ["arithmetique", "harmonique"]:
    data = np.array([volumes_finis(N, moyenne) for N in N_values])
    h, E_inf, E_H1 = data.T
    p_inf = np.polyfit(np.log(h[-4:]), np.log(E_inf[-4:]), 1)[0]
    p_H1 = np.polyfit(np.log(h[-4:]), np.log(E_H1[-4:]), 1)[0]
    resultats[moyenne] = data
    print(f"\nMoyenne {moyenne}")
    print(f"Ordre L_inf : {p_inf:.4f}")
    print(f"Ordre H1    : {p_H1:.4f}")

# Consistent plotting style
plt.rcParams.update({
    "font.family": "serif",
    "font.size": 11,
    "mathtext.fontset": "stix",
})

# Separate convergence plots
for moyenne, data in resultats.items():
    h, E_inf, E_H1 = data.T
    fig, ax = plt.subplots(figsize=(4, 5))

    ax.loglog(h, E_inf, color="red", marker="o", linestyle="--",
              markersize=4, linewidth=1.2, label=r"Erreur $L^\infty$")
    ax.loglog(h, E_H1, color="black", marker="x", linestyle=":",
              markersize=4, linewidth=1.2, label=r"Erreur $H^1$")

    # Reference slopes positioned to avoid crossing the error curves
    if moyenne == "arithmetique":
        ax.loglog(h, 1.1 * h, color="blue", linewidth=1.2)
        ax.loglog(h, 0.5 * np.sqrt(h), color="green", linewidth=1.2)
        ax.text(0.038, 0.044, r"$\mathcal{O}(h)$", fontsize=12)
        ax.text(0.038, 0.11, r"$\mathcal{O}(h^{1/2})$", fontsize=12)
    else:
        ax.loglog(h, 2 * h, color="blue", linewidth=1.2)
        ax.text(0.038, 0.08, r"$\mathcal{O}(h)$", fontsize=12)

    ax.set_xlabel(r"$h$")
    ax.set_ylabel("Erreur")
    ax.set_xlim(1e-4, 2e-1)
    ax.set_ylim(1e-5, 1)
    ax.grid(True, which="both", linestyle=":", linewidth=0.5, alpha=0.4)
    ax.legend(loc="upper left", fontsize=9, frameon=True, edgecolor="black")
    ax.tick_params(direction="in", which="both", top=True, right=True)
    fig.tight_layout()
    fig.savefig(f"convergence_{moyenne}.pdf", bbox_inches="tight")
    fig.savefig(f"convergence_{moyenne}.png", dpi=300, bbox_inches="tight")

plt.show()

# Export the numerical data for PGFPlots
A = resultats["arithmetique"]
H = resultats["harmonique"]
np.savetxt(
    "convergence_beta.dat",
    np.column_stack([A[:, 0], A[:, 1], A[:, 2], H[:, 1], H[:, 2]]),
    header="h arithInf arithH1 harmInf harmH1",
    comments="",
    fmt="%.10e",
)
