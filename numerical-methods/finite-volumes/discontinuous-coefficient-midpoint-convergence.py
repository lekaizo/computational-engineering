"""Convergence of a cell-centred finite-volume discretization.

Model: -(beta u')' = 10 on (0, 1), with u(0) = u(1) = 0.
The diffusion coefficient is 4 to the left of x = 0.4 and 1 to its right.

The study compares uniform and nonuniform meshes with midpoint cell
centres and weighted harmonic transmissibilities.

Dependencies: NumPy and Matplotlib.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


INTERFACE = 0.4
BETA_LEFT = 4.0
BETA_RIGHT = 1.0
SOURCE = 10.0
MU = (
    INTERFACE * (1 - INTERFACE) * (BETA_LEFT - BETA_RIGHT)
    / (INTERFACE * BETA_RIGHT + (1 - INTERFACE) * BETA_LEFT)
)


def exact_solution(x):
    """Evaluate the analytical solution at the given coordinates."""
    left = SOURCE / (2 * BETA_LEFT) * x * (1 + MU - x)
    right = SOURCE / (2 * BETA_RIGHT) * (1 - x) * (x - MU)
    return np.where(x <= INTERFACE, left, right)


def finite_volume_errors(n, uniform, harmonic=True, midpoint=True):
    """Return mesh size, maximum error, and discrete H1 error."""
    # Multiples of ten place the material interface on a cell face.
    if n < 10 or n % 10:
        raise ValueError("The number of cells must be a multiple of ten.")

    k = 2 * n // 5
    widths = np.ones(n) / n if uniform else np.tile([0.75, 1.25], n // 2) / n
    faces = np.r_[0.0, np.cumsum(widths)]
    faces[k], faces[-1] = INTERFACE, 1.0

    theta = 0.5 if midpoint else np.where(np.arange(n) < k, 0.25, 0.70)
    centres = faces[:-1] + theta * np.diff(faces)
    x = np.r_[0.0, centres, 1.0]
    distances = np.diff(x)

    # Equations for the discrete face resistances and interface flux.
    beta = np.where(np.arange(n + 1) < k, BETA_LEFT, BETA_RIGHT)
    resistance = distances / beta

    harmonic_resistance = (
        (INTERFACE - x[k]) / BETA_LEFT
        + (x[k + 1] - INTERFACE) / BETA_RIGHT
    )
    arithmetic_resistance = 2 * distances[k] / (BETA_LEFT + BETA_RIGHT)
    resistance[k] = harmonic_resistance if harmonic else arithmetic_resistance

    # F_right - F_left = integral(f dx), with homogeneous Dirichlet data.
    integrated_source = SOURCE * faces
    flux = integrated_source - (
        np.dot(resistance, integrated_source) / np.sum(resistance)
    )
    numerical_solution = np.r_[0.0, -np.cumsum(resistance * flux)]
    numerical_solution[-1] = 0.0

    error = exact_solution(x) - numerical_solution
    error_inf = np.max(np.abs(error))
    error_h1 = np.sqrt(np.sum(np.diff(error) ** 2 / distances))

    return np.max(distances), error_inf, error_h1


def convergence_study(cell_counts, uniform, harmonic=True, midpoint=True):
    """Evaluate the numerical errors over successive mesh refinements."""
    return np.array([
        finite_volume_errors(n, uniform, harmonic, midpoint)
        for n in cell_counts
    ])


def convergence_rates(data):
    """Fit the convergence orders on the four finest meshes."""
    log_h = np.log(data[-4:, 0])
    log_errors = np.log(data[-4:, 1:])
    return np.polyfit(log_h, log_errors, 1)[0]


def plot_convergence(nonuniform, uniform):
    """Create the two comparable log-log convergence diagrams."""
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.size": 9,
        "mathtext.fontset": "cm",
        "pdf.fonttype": 42,
    })
    fig, axes = plt.subplots(1, 2, figsize=(5.8, 4.5))

    cases = [
        (nonuniform, "Maillage non uniforme", 1.0, 0.65, 0.55, r"$\mathcal{O}(h)$"),
        (uniform, "Maillage uniforme", 1.5, 1.2, 0.50, r"$\mathcal{O}(h^{3/2})$"),
    ]

    for ax, (data, title, order, c_h1, c_inf, label_h1) in zip(axes, cases):
        h, error_inf, error_h1 = data.T

        ax.loglog(h, error_inf, "o--", color="#bc1e23",
                  linewidth=0.9, markersize=3.1, label=r"Erreur $L^\infty$")
        ax.loglog(h, error_h1, "x:", color="black",
                  linewidth=0.75, markersize=3.3, label=r"Erreur $H^1$")
        ax.loglog(h, c_h1 * h ** order, color="green", linewidth=1)
        ax.loglog(h, c_inf * h ** 2, color="blue", linewidth=1)

        ax.text(0.029, 1.04 * c_h1 * h[0] ** order, label_h1,
                fontsize=9, va="center")
        ax.text(0.029, 0.95 * c_inf * h[0] ** 2, r"$\mathcal{O}(h^2)$",
                fontsize=9, va="center")

        ax.set(xlim=(1e-4, 0.3), ylim=(1e-8, 1e-1),
               xlabel=r"$h$", ylabel="Erreur")
        ax.set_title(title + "\nCentres milieux\nMoyenne harmonique",
                     fontsize=9, pad=4)
        ax.set_box_aspect(2)
        ax.grid(True, which="major", linestyle=":", color="0.5", linewidth=0.6)
        ax.tick_params(which="both", direction="in", top=True, right=True,
                       labelsize=8)
        ax.legend(loc="upper left", fontsize=7, fancybox=False,
                  framealpha=1, edgecolor="black")

    fig.subplots_adjust(left=0.12, right=0.94, bottom=0.11, top=0.85, wspace=0.47)
    return fig


def main():
    """Run the numerical study and export reproducible results."""
    cell_counts = 40 * 2 ** np.arange(8)
    nonuniform = convergence_study(cell_counts, uniform=False)
    uniform = convergence_study(cell_counts, uniform=True)

    print("Finite-volume convergence study")
    print(f"{'Mesh / interface mean':<38}{'L_inf':>10}{'H1':>10}")
    print("-" * 58)

    comparisons = [
        ("Nonuniform / harmonic / midpoint", nonuniform),
        ("Uniform / harmonic / midpoint", uniform),
        ("Nonuniform / arithmetic / midpoint",
         convergence_study(cell_counts, False, harmonic=False)),
        ("Uniform / arithmetic / midpoint",
         convergence_study(cell_counts, True, harmonic=False)),
        ("Uniform / harmonic / off-centre",
         convergence_study(cell_counts, True, midpoint=False)),
    ]
    for description, data in comparisons:
        p_inf, p_h1 = convergence_rates(data)
        print(f"{description:<38}{p_inf:>10.4f}{p_h1:>10.4f}")

    # Save results next to the script, or in the notebook working directory.
    directory = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
    output = directory / "results"
    output.mkdir(exist_ok=True)

    np.savetxt(
        output / "convergence_milieux.dat",
        np.column_stack((nonuniform, uniform)),
        fmt="%.12g",
        header="h_nonuniforme inf_nonuniforme h1_nonuniforme h_uniforme inf_uniforme h1_uniforme",
        comments="",
    )

    fig = plot_convergence(nonuniform, uniform)
    fig.savefig(output / "convergence_milieux.pdf", bbox_inches="tight")
    fig.savefig(output / "convergence_milieux.png", dpi=300, bbox_inches="tight")

    print(f"\nResults saved in: {output}")
    plt.show()


if __name__ == "__main__":
    main()
