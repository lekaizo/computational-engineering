"""Laplacian regularization using successive Poisson problems.

Solve -Delta u1 = f and -Delta u2 = u1 on the unit square,
with homogeneous Dirichlet boundary conditions and finite differences.
Dependencies: numpy, scipy, matplotlib.
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.sparse import diags, kronsum
from scipy.sparse.linalg import spsolve

# 1. Mesh of the unit square
N = 20
h = 1 / N
x = np.linspace(0, 1, N + 1)
y = np.linspace(0, 1, N + 1)
X, Y = np.meshgrid(x, y)

# 2. Reproducible random source
np.random.seed(55)
f = np.random.uniform(-100, 100, (N + 1, N + 1))

# 3. Five-point discretization of the negative Laplacian
T = diags([-1, 2, -1], [-1, 0, 1], shape=(N - 1, N - 1))
A = kronsum(T, T, format="csc") / h**2

# 4. Solve -Delta u = F with u = 0 on the boundary
def poisson(F):
    u = np.zeros_like(F, dtype=float)
    u[1:-1, 1:-1] = spsolve(
        A, F[1:-1, 1:-1].ravel()
    ).reshape(N - 1, N - 1)
    return u


u1 = poisson(f)
u2 = poisson(u1)

# 5. Generate independent figures for each surface
plt.rcParams.update({
    "font.family": "serif",
    "font.size": 12,
    "mathtext.fontset": "stix",
})

surfaces = [f, u1, u2]
names = ["source_initiale", "solution_u1", "solution_u2"]

for Z, name in zip(surfaces, names):
    fig = plt.figure(figsize=(7, 5))
    ax = fig.add_subplot(111, projection="3d")

    ax.plot_surface(
        X, Y, Z,
        cmap="jet",
        edgecolor="black",
        linewidth=0.25,
        rstride=1,
        cstride=1,
        antialiased=True,
    )

    ax.view_init(elev=25, azim=-135)
    ax.set_box_aspect((1, 1, 0.55))
    ax.set_xticks(np.linspace(0, 1, 6))
    ax.set_yticks(np.linspace(0, 1, 6))
    ax.grid(False)

    fig.tight_layout()
    fig.savefig(name + ".pdf", bbox_inches="tight")
    fig.savefig(name + ".png", dpi=300, bbox_inches="tight")

plt.show()
