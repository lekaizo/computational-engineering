"""Finite volumes: convergence with midpoint cell centres.

Problem: -(beta*u')' = 10 on (0,1), u(0)=u(1)=0,
beta=4 on (0,0.4), beta=1 on (0.4,1).
Compare uniform and alternating nonuniform meshes with harmonic fluxes.
Run the script directly or paste all of it into a Jupyter/Colab cell.
Figures and data are saved in the working directory.
"""
from pathlib import Path
import numpy as np
import matplotlib
import matplotlib.pyplot as plt

ALPHA, BETA_M, BETA_P, GAMMA = 0.4, 4.0, 1.0, 10.0
MU = ALPHA*(1-ALPHA)*(BETA_M-BETA_P)/(ALPHA*BETA_P+(1-ALPHA)*BETA_M)


def solution_exacte(x):
    return np.where(x <= ALPHA,
                    GAMMA/(2*BETA_M)*x*(1+MU-x),
                    GAMMA/(2*BETA_P)*(1-x)*(x-MU))


def volumes_finis(N, uniforme, moyenne="harmonique", milieux=True):
    # N multiple of 10: the interface x=0.4 is a cell face.
    if N < 10 or N % 10:
        raise ValueError("N must be a positive multiple of 10.")
    k = 2*N//5
    hi = np.ones(N)/N if uniforme else np.tile([0.75, 1.25], N//2)/N
    interfaces = np.r_[0.0, np.cumsum(hi)]
    interfaces[k], interfaces[-1] = ALPHA, 1.0
    theta = 0.5 if milieux else np.where(np.arange(N)<k, 0.25, 0.70)
    centres = interfaces[:-1]+theta*np.diff(interfaces)
    x = np.r_[0.0, centres, 1.0]
    d = np.diff(x)
    h = np.max(d)

    # From F = -(u_right-u_left)/R and the conservative balance.
    R = d/np.where(np.arange(N+1)<k, BETA_M, BETA_P)
    if moyenne == "harmonique":
        R[k] = (ALPHA-x[k])/BETA_M+(x[k+1]-ALPHA)/BETA_P
    elif moyenne == "arithmetique":
        R[k] = d[k]/((BETA_M+BETA_P)/2)
    else:
        raise ValueError("Unknown interface mean.")

    # F_{i+1/2}=F_{1/2}+gamma*x_{i+1/2}; impose sum(R*F)=0.
    Q = GAMMA*interfaces
    F = Q-np.dot(R,Q)/np.sum(R)
    u = np.r_[0.0, -np.cumsum(R*F)]
    assert np.allclose(np.diff(F), GAMMA*np.diff(interfaces))
    assert abs(u[-1]) < 1e-10
    u[-1] = 0.0

    e = solution_exacte(x)-u
    return h, np.max(np.abs(e)), np.sqrt(np.sum(np.diff(e)**2/d))


def etude(N_values, uniforme, moyenne="harmonique", milieux=True):
    return np.array([volumes_finis(N, uniforme, moyenne, milieux)
                     for N in N_values])


def ordres(data):
    return np.polyfit(np.log(data[-4:, 0]), np.log(data[-4:, 1:]), 1)[0]


def main():
    print("Calcul de la convergence...", flush=True)
    N_values = 40*2**np.arange(8)
    nonuniforme = etude(N_values, False)
    uniforme = etude(N_values, True)
    data = np.column_stack((nonuniforme[:,0], nonuniforme[:,1:],
                            uniforme[:,0], uniforme[:,1:]))
    # __file__ is not defined when code is pasted into Colab/Jupyter.
    dossier = Path.cwd()
    np.savetxt(dossier/"convergence_milieux.dat", data, fmt="%.12g",
               header="h_nonuniforme inf_nonuniforme h1_nonuniforme h_uniforme inf_uniforme h1_uniforme",
               comments="")

    print("\nMoyenne harmonique, centres aux milieux :")
    for nom, resultat in [("Non uniforme", nonuniforme), ("Uniforme", uniforme)]:
        print(f"{nom}: L_inf={ordres(resultat)[0]:.4f}, H1={ordres(resultat)[1]:.4f}")
    print("\nMoyenne arithmetique, centres aux milieux :")
    for uniform in (False, True):
        p_inf, p_h1 = ordres(etude(N_values, uniform, "arithmetique"))
        nom = "Uniforme" if uniform else "Non uniforme"
        print(f"{nom}: L_inf={p_inf:.4f}, H1={p_h1:.4f}")
    p_inf, p_h1 = ordres(etude(N_values, True, milieux=False))
    print(f"Maillage uniforme, centres quelconques: L_inf={p_inf:.4f}, H1={p_h1:.4f}")
    assert np.allclose(ordres(nonuniforme), [2, 1], atol=.015)
    assert np.allclose(ordres(uniforme), [2, 1.5], atol=.015)

    plt.rcParams.update({"font.family": "sans-serif", "font.size": 9,
                         "mathtext.fontset": "cm", "pdf.fonttype": 42})
    fig, axes = plt.subplots(1,2,figsize=(5.8,4.5))
    for ax, resultat, nom, p, c1, c2 in [
        (axes[0], nonuniforme, "maillage non-uniforme", 1.0, .65, .55),
        (axes[1], uniforme, "maillage uniforme", 1.5, 1.2, .50),
    ]:
        h, err_inf, err_h1 = resultat.T
        ax.loglog(h, err_inf, "o--", color="#bc1e23", linewidth=.9,
                  markersize=3.1, label=r"erreur $L^\infty$")
        ax.loglog(h, err_h1, "x:", color="black", linewidth=.75,
                  markersize=3.3, label=r"erreur $H^1$")
        ax.loglog(h, c1*h**p, color="green", linewidth=1)
        ax.loglog(h, c2*h**2, color="blue", linewidth=1)
        ax.text(.029, c1*h[0]**p*1.04,
                r"$\mathcal{O}(h)$" if p==1 else r"$\mathcal{O}(h^{3/2})$",
                fontsize=10, ha="left", va="center")
        ax.text(.029, c2*h[0]**2*.95, r"$\mathcal{O}(h^2)$",
                fontsize=10, ha="left", va="center")
        ax.set(xlim=(1e-4,.3), ylim=(1e-8,1e-1), xlabel=r"$h$", ylabel="erreur")
        ax.set_title(nom+"\ncentres milieux\nmoyenne harmonique", fontsize=9, pad=4)
        ax.set_box_aspect(2)
        ax.grid(True, which="major", linestyle=":", color="0.5", linewidth=.6)
        ax.tick_params(which="both", direction="in", top=True, right=True, labelsize=8)
        ax.legend(loc="upper left", fontsize=7, frameon=True, fancybox=False,
                  framealpha=1, edgecolor="black", borderpad=.28, handlelength=1.6)
    fig.subplots_adjust(left=.12, right=.94, bottom=.11, top=.85, wspace=.47)
    fig.savefig(dossier/"convergence_milieux.pdf", bbox_inches="tight", pad_inches=.07)
    fig.savefig(dossier/"convergence_milieux.png", dpi=300, bbox_inches="tight", pad_inches=.07)
    for nom in ("convergence_milieux.dat", "convergence_milieux.pdf",
                "convergence_milieux.png"):
        print(f"Fichier cree : {dossier / nom}", flush=True)

    # Explicit inline display in notebooks; normal GUI display on desktop.
    try:
        from IPython import get_ipython
        shell = get_ipython()
        notebook = shell is not None and getattr(shell, "kernel", None) is not None
    except ImportError:
        notebook = False

    if notebook:
        from IPython.display import Image, display
        plt.close(fig)
        display(Image(filename=str(dossier / "convergence_milieux.png")))
    elif str(matplotlib.get_backend()).lower() in {"agg", "pdf", "svg", "ps", "cairo", "template", "pgf"}:
        print("Affichage graphique non disponible : ouvrez le fichier PNG ou PDF indique.", flush=True)
        plt.close(fig)
    else:
        plt.show(block=True)


if __name__ == "__main__":
    main()
