"""Exact solution of a 1D elliptic problem with discontinuous diffusion.

Solve -(beta*u')' = gamma on (0, 1), with u(0) = u(1) = 0.
The solution and its flux are continuous at x = alpha.
This analytical solution serves as a finite-volume benchmark.
Dependencies: numpy, matplotlib.
"""

import numpy as np
import matplotlib.pyplot as plt

# Problem parameters
alpha = 0.4
beta_m = 4
beta_p = 1
gamma = 10

# Interface coefficient
mu = (alpha * (1 - alpha) * (beta_m - beta_p)
      / (alpha * beta_p + (1 - alpha) * beta_m))

# Discretization of both subintervals for plotting
x1 = np.linspace(0, alpha, 200)
x2 = np.linspace(alpha, 1, 200)

# Exact solution
u1 = gamma / (2 * beta_m) * x1 * (1 + mu - x1)
u2 = gamma / (2 * beta_p) * (1 - x2) * (x2 - mu)

# Plot configuration
plt.rcParams.update({
    "font.family": "serif",
    "font.size": 11,
    "mathtext.fontset": "stix",
})

fig, ax = plt.subplots(figsize=(5, 4))

ax.plot(x1, u1, color="black", linewidth=1.5)
ax.plot(x2, u2, color="black", linewidth=1.5)

# Discontinuity interface
ax.axvline(alpha, color="black", linestyle="--", linewidth=0.9)
ax.text(0.44, 0.045, r"$\alpha=0.4$")

# Axes
ax.set_xlim(0, 1)
ax.set_ylim(0, 0.7)
ax.set_xticks(np.linspace(0, 1, 6))
ax.set_yticks(np.linspace(0, 0.7, 8))
ax.set_xlabel(r"$x$")
ax.set_ylabel(r"$u$")
ax.tick_params(direction="in", top=True, right=True)
ax.grid(False)

fig.tight_layout()

# Export vector and raster figures
fig.savefig("solution_exacte_beta.pdf", bbox_inches="tight")
fig.savefig("solution_exacte_beta.png", dpi=300, bbox_inches="tight")

plt.show()
