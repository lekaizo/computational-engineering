from pathlib import Path
import numpy as np
from scipy.sparse import diags, eye, kron
from scipy.sparse.linalg import spsolve
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.colors import Normalize
from matplotlib.patches import Rectangle
from matplotlib.ticker import MultipleLocator

L, H, V0 = 0.10, 0.06, 100.0
EPS = 8.8541878128e-12
k = np.pi / L
RESOLUTIONS = (20, 40, 80, 160)
BLUE, RED = "#174A7E", "#A62C2B"
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Libertinus Serif", "STIXGeneral", "DejaVu Serif"],
    "mathtext.fontset": "stix", "font.size": 11, "axes.labelsize": 11,
    "xtick.labelsize": 10, "ytick.labelsize": 10, "legend.fontsize": 10,
    "axes.linewidth": 0.8, "xtick.direction": "in", "ytick.direction": "in",
    "pdf.fonttype": 42, "savefig.facecolor": "white"
})


def g(x):
    return V0 * np.sin(k*x)


def exact(x, y):
    return g(x) * np.sinh(k*y) / np.sinh(k*H)


def field_exact(x, y):
    return (-V0*k*np.cos(k*x)*np.sinh(k*y)/np.sinh(k*H),
            -V0*k*np.sin(k*x)*np.cosh(k*y)/np.sinh(k*H))


def matrix_1d(n):
    d = np.full(n, 2.0)
    d[[0, -1]] = 3.0
    return diags([-np.ones(n-1), d, -np.ones(n-1)], [-1, 0, 1], format="csr")


def solve(nx):
    ny = 3*nx//5
    hx, hy = L/nx, H/ny
    x, y = (np.arange(nx)+0.5)*hx, (np.arange(ny)+0.5)*hy
    X, Y = np.meshgrid(x, y)
    A = (hy/hx*kron(eye(ny), matrix_1d(nx)) +
         hx/hy*kron(matrix_1d(ny), eye(nx))).tocsr()
    b = np.zeros((ny, nx))
    b[-1] = 2*hx/hy*g(x)
    v = spsolve(A, b.ravel()).reshape(ny, nx)
    vy, vx = np.gradient(v, hy, hx, edge_order=2)
    return dict(nx=nx, ny=ny, hx=hx, hy=hy, x=x, y=y, X=X, Y=Y,
                V=v, U=exact(X, Y), Ex=-vx, Ey=-vy,
                residual=np.linalg.norm(A@v.ravel()-b.ravel(), np.inf),
                A=A, b=b)


def seminorm(v, hx, hy, top):
    return np.sqrt(hy/hx*np.sum(np.diff(v, axis=1)**2) +
                   hx/hy*np.sum(np.diff(v, axis=0)**2) +
                   2*hy/hx*np.sum(v[:, 0]**2+v[:, -1]**2) +
                   2*hx/hy*np.sum(v[0]**2+(v[-1]-top)**2))


def diagnostics(s):
    v, u, hx, hy = s["V"], s["U"], s["hx"], s["hy"]
    e = v-u
    ex, ey = field_exact(s["X"], s["Y"])
    err_E = np.sqrt(np.sum((s["Ex"]-ex)**2+(s["Ey"]-ey)**2) /
                    np.sum(ex**2+ey**2))
    charges = EPS*np.array([-2*hy/hx*np.sum(v[:,0]),
                           -2*hy/hx*np.sum(v[:,-1]),
                           -2*hx/hy*np.sum(v[0]),
                            2*hx/hy*np.sum(g(s["x"])-v[-1])])
    qexact = EPS*V0*np.array([-np.tanh(k*H/2), -np.tanh(k*H/2),
                            -2/np.sinh(k*H), 2/np.tanh(k*H)])
    W = EPS/2*seminorm(v,hx,hy,g(s["x"]))**2
    Wexact = EPS*V0**2*k*L/(4*np.tanh(k*H))
    return dict(nx=s["nx"], ny=s["ny"], h=np.hypot(hx,hy),
                E0=np.linalg.norm(e)/np.linalg.norm(u),
                Einf=np.max(np.abs(e))/V0,
                E1=seminorm(e,hx,hy,0)/seminorm(u,hx,hy,g(s["x"])),
                EE=err_E, W=W, Wexact=Wexact, Wrel=abs(W-Wexact)/Wexact,
                Qleft=charges[0], Qright=charges[1], Qbottom=charges[2],
                Qtop=charges[3], Qtop_exact=qexact[3],
                Qrel=abs(charges[-1]-qexact[-1])/qexact[-1],
                balance=abs(charges.sum())/abs(charges[-1]),
                residual=s["residual"], Vmin=v.min(), Vmax=v.max())


def study():
    solutions = [solve(n) for n in RESOLUTIONS]
    rows = [diagnostics(s) for s in solutions]
    for i, r in enumerate(rows):
        for key in ("E0","Einf","E1","EE","Wrel","Qrel"):
            r["p_"+key] = (np.nan if i==0 else
                np.log(rows[i-1][key]/r[key])/np.log(rows[i-1]["h"]/r["h"]))
    return solutions, rows


def print_table(rows):
    print("  Nx   Ny     h (mm)       E0          E1          E_E       p0     p1")
    for r in rows:
        print(f'{r["nx"]:4d} {r["ny"]:4d} {1e3*r["h"]:10.4f} '
              f'{r["E0"]:11.4e} {r["E1"]:11.4e} {r["EE"]:11.4e} '
              f'{r["p_E0"]:6.3f} {r["p_E1"]:6.3f}')
    r=rows[-1]
    print(f'\nÉnergie : {r["W"]*1e9:.7f} nJ/m ; exacte : {r["Wexact"]*1e9:.7f} nJ/m')
    print(f'Charge haute : {r["Qtop"]*1e9:.7f} nC/m ; exacte : {r["Qtop_exact"]*1e9:.7f} nC/m')
    print(f'Bilan relatif : {r["balance"]:.3e} ; résidu infini : {r["residual"]:.3e} V')


def geometry():
    fig, ax = plt.subplots(figsize=(7.0, 3.15))
    ax.set(xlim=(-1.6, 10.7), ylim=(-1.1, 3.95), aspect="equal")
    ax.axis("off")
    ax.add_patch(Rectangle((0,0),5.6,3.36,facecolor=".97",edgecolor="none"))
    ax.plot([0,0,5.6,5.6],[3.36,0,0,3.36],color="black",lw=1.4)
    ax.plot([0,5.6],[3.36,3.36],color=BLUE,lw=1.6)
    ax.text(2.8,3.57,r"$\Gamma_T:\ V=g(x)$",ha="center",color=BLUE)
    ax.text(2.8,2.25,r"$\Omega$",ha="center")
    ax.text(2.8,1.65,r"$\rho_f=0,\quad\varepsilon=\varepsilon_0$",ha="center")
    ax.text(2.8,.88,r"$V=0$ sur $\Gamma_G\cup\Gamma_D\cup\Gamma_B$",ha="center")
    ax.text(-.13,1.68,r"$\Gamma_G$",ha="right",va="center")
    ax.text(5.73,1.68,r"$\Gamma_D$",ha="left",va="center")
    ax.text(2.8,-.24,r"$\Gamma_B$",ha="center",va="top")
    for x in (0,5.6): ax.plot([x,x],[-.32,-.92],color=".65",lw=.6)
    for y in (0,3.36): ax.plot([-1.06,-.26],[y,y],color=".65",lw=.6)
    ax.annotate("",xy=(5.6,-.78),xytext=(0,-.78),arrowprops=dict(arrowstyle="<->",lw=.8))
    ax.text(2.8,-.82,"$L$",ha="center",va="top")
    ax.annotate("",xy=(-.94,3.36),xytext=(-.94,0),arrowprops=dict(arrowstyle="<->",lw=.8))
    ax.text(-1.05,1.68,"$H$",ha="right",va="center")
    ax.annotate("",(1.08,0),(0,0),arrowprops=dict(arrowstyle="->",lw=.8))
    ax.annotate("",(0,1.03),(0,0),arrowprops=dict(arrowstyle="->",lw=.8))
    ax.text(1.1,.12,"$x$"); ax.text(.12,1.07,"$y$"); ax.text(-.12,-.12,"$O$",ha="right",va="top")
    x0,y0=7.25,.53
    x=np.linspace(0,2.65,300)
    v=1.85*np.sin(np.pi*x/2.65)
    ax.fill_between(x0+x,y0,y0+v,color=BLUE,alpha=.09)
    ax.plot(x0+x,y0+v,color=BLUE,lw=1.4)
    ax.annotate("",(x0+3.0,y0),(x0-.14,y0),arrowprops=dict(arrowstyle="->",lw=.8))
    ax.annotate("",(x0,y0+2.48),(x0,y0-.12),arrowprops=dict(arrowstyle="->",lw=.8))
    ax.plot([x0,x0+1.325,x0+1.325],[y0+1.85,y0+1.85,y0],ls="--",color=".6",lw=.7)
    ax.text(x0,y0+2.55,r"$g(x)$",ha="center")
    ax.text(x0+3.08,y0,"$x$",va="center")
    ax.text(x0-.12,y0+1.85,r"$V_0$",ha="right",va="center")
    for xx,label in ((0,"$0$"),(1.325,"$L/2$"),(2.65,"$L$")):
        ax.text(x0+xx,y0-.13,label,ha="center",va="top")
    ax.text(x0+1.325,y0-.82,r"$g(x)=V_0\sin(\pi x/L)$",ha="center",color=BLUE)
    fig.subplots_adjust(left=.01,right=.99,bottom=.02,top=.98)
    return fig


def stencil():
    fig, ax = plt.subplots(figsize=(5.9, 4.15))
    ax.set_aspect(2.4/2.8)
    ax.axis("off")
    ax.add_patch(Rectangle((1,1),2,1,color=".95",zorder=0))
    for i in range(5):
        ax.plot([i,i],[0,3],color=".70",lw=.55,zorder=1)
    for j in range(4):
        ax.plot([0,4],[j,j],color=".70",lw=.55,zorder=1)
    for i in (1,2):
        ax.add_patch(Rectangle((i,1),1,1,fill=False,ec="black",lw=.95,zorder=2))
    ax.plot([2,2],[1,2],color="black",lw=1.35,zorder=3)
    ax.text(2,2.11,r"$e$",ha="center",va="bottom")
    ax.plot([1.5,2.5],[1.5,1.5],"k--",lw=.7)
    for x in (1.5,2.5):
        ax.plot([x,x],[.5,2.5],"k--",lw=.7)
        ax.plot([x]*3,[.5,1.5,2.5],"ko",ms=3.4,zorder=5)
    ax.plot(2,1.5,"ko",ms=2.7,zorder=5)
    ax.plot([1.875,1.875,2],[1.5,1.645,1.645],color="black",lw=.65)
    ax.annotate("",xy=(2.37,1.5),xytext=(2,1.5),
                arrowprops=dict(arrowstyle="-|>",lw=.95,color="black",shrinkA=0,shrinkB=0))
    ax.text(2.185,1.69,r"$\vec{n}_{K,e}$",ha="center",va="bottom")
    ax.text(1.18,1.84,r"$K$",ha="center",va="center")
    ax.text(2.82,1.84,r"$L$",ha="center",va="center")
    ax.text(1.44,1.32,r"$\vec{x}_K$",ha="right",va="top")
    ax.text(2.59,1.32,r"$\vec{x}_L$",ha="left",va="top")
    ax.text(2.10,1.22,r"$\vec{x}_e$",ha="left",va="center")
    for x, i in ((1.5,"i"),(2.5,"i+1")):
        ax.text(x,2.65,r"$\vec{x}_{"+i+r",j+1}$",ha="center",va="bottom")
        ax.text(x,.35,r"$\vec{x}_{"+i+r",j-1}$",ha="center",va="top")
    for x in (1,2):
        ax.plot([x,x],[-.08,-.40],color=".65",lw=.55)
    for y in (1,2):
        ax.plot([-.40,-.08],[y,y],color=".65",lw=.55)
    ax.annotate("",xy=(2,-.32),xytext=(1,-.32),
                arrowprops=dict(arrowstyle="<->",color="black",lw=.75,shrinkA=0,shrinkB=0))
    ax.annotate("",xy=(-.32,2),xytext=(-.32,1),
                arrowprops=dict(arrowstyle="<->",color="black",lw=.75,shrinkA=0,shrinkB=0))
    ax.text(1.5,-.45,r"$h_x$",ha="center",va="top")
    ax.text(-.46,1.5,r"$h_y$",ha="right",va="center")
    ax.set(xlim=(-.76,4.08),ylim=(-.70,3.05))
    fig.subplots_adjust(left=.035,right=.985,bottom=.035,top=.985)
    return fig


def convergence(rows):
    fig,ax=plt.subplots(figsize=(4.55,3.45),layout="constrained")
    h=np.array([r["h"] for r in rows])
    e0=np.array([r["E0"] for r in rows])
    e1=np.array([r["E1"] for r in rows])
    ax.loglog(h,e0,"o--",mfc="white",mec=RED,color=RED,lw=1.4,label=r"$E_0$")
    ax.loglog(h,e1,"s:",mfc="white",mec="black",color="black",lw=1.4,label=r"$E_1$")
    ax.loglog(h,2.25*e1[0]*(h/h[0]),color="#29763B",lw=1.1,label=r"$\mathcal{O}(h)$")
    ax.loglog(h,.42*e0[0]*(h/h[0])**2,color=BLUE,lw=1.1,label=r"$\mathcal{O}(h^2)$")
    ax.set(xlabel=r"$h$ (m)",ylabel="Erreur relative",xlim=(.00075,.0085),ylim=(1e-5,.06))
    ax.set_xticks(h[::-1],[f"{v:.4f}" for v in h[::-1]])
    ax.tick_params(axis="x",which="minor",labelbottom=False)
    ax.grid(which="both",ls=":",color=".82",lw=.6)
    ax.tick_params(which="both",top=True,right=True)
    ax.legend(loc="upper left",frameon=True,edgecolor=".7",fancybox=False)
    return fig


def subcaption(ax, text):
    ax.annotate(text, xy=(.5,0), xycoords="axes fraction",
                xytext=(0,-43), textcoords="offset points",
                ha="center",va="top",annotation_clip=False)


def axes_map(ax):
    ax.set(xlabel="$x$ (mm)",ylabel="$y$ (mm)",aspect="equal",
           xlim=(0,100),ylim=(0,60))
    ax.xaxis.set_major_locator(MultipleLocator(20))
    ax.yaxis.set_major_locator(MultipleLocator(20))


def potential(s):
    fig, axs=plt.subplots(1,2,figsize=(6.8,3.15),layout="constrained")
    for ax,z,title in zip(axs,(s["V"],s["U"]),("(a) Volumes finis","(b) Solution analytique")):
        im=ax.imshow(z,extent=(0,100,0,60),origin="lower",cmap="viridis",
                     vmin=0,vmax=V0,interpolation="nearest")
        axes_map(ax); subcaption(ax,title)
    fig.colorbar(im,ax=axs,label="$V$ (V)",shrink=.81,pad=.03)
    return fig


def comparison(s):
    j=np.argmin(np.abs(s["y"]-H/2))
    fig, axs=plt.subplots(1,2,figsize=(6.8,3.45),layout="constrained")
    x=s["x"]*1e3
    axs[0].plot(x,s["U"][j],color=".15",label="Analytique")
    axs[0].plot(x[::8],s["V"][j,::8],"o",mfc="white",mec=BLUE,ms=4,label="Volumes finis")
    axs[0].set(xlabel="$x$ (mm)",ylabel="$V$ (V)")
    subcaption(axs[0],r"(a) Coupe à $y=%.2f$ mm"%(1e3*s["y"][j]))
    axs[0].legend(frameon=False,loc="lower center",fontsize=9)
    axs[1].plot(x,1e3*(s["V"][j]-s["U"][j]),color=RED)
    axs[1].set(xlabel="$x$ (mm)",ylabel="$V_h-V$ (mV)")
    subcaption(axs[1],"(b) Écart signé")
    for ax in axs: ax.grid(lw=.5,alpha=.3); ax.set_xlim(0,100)
    return fig


def electric_field(s):
    ex,ey=s["Ex"],s["Ey"]
    ex0,ey0=field_exact(s["X"],s["Y"])
    vmax=np.max(np.hypot(ex0,ey0))/1e3
    fig, axs=plt.subplots(1,2,figsize=(6.8,3.15),layout="constrained")
    for ax, a,b,title in zip(axs,(ex,ex0),(ey,ey0),("(a) Volumes finis","(b) Solution analytique")):
        im=ax.imshow(np.hypot(a,b)/1e3,extent=(0,100,0,60),origin="lower",
                     cmap="magma",norm=Normalize(0,vmax),interpolation="nearest")
        q=(slice(5,None,12),slice(5,None,16))
        ax.quiver(s["X"][q]*1e3,s["Y"][q]*1e3,a[q]/1e3,b[q]/1e3,
                  color="white",scale=28,width=.006,headwidth=3.3)
        axes_map(ax); subcaption(ax,title)
    fig.colorbar(im,ax=axs,label=r"$|\vec{E}|$ (kV/m)",shrink=.81,pad=.03)
    return fig


def charge_energy(rows):
    fig,ax=plt.subplots(figsize=(5.4,3.2),layout="constrained")
    r=rows[-1]; labels=[r"$\Gamma_G$",r"$\Gamma_D$",r"$\Gamma_B$",r"$\Gamma_T$"]
    q=np.array([r["Qleft"],r["Qright"],r["Qbottom"],r["Qtop"]])*1e9
    q0=EPS*V0*np.array([-np.tanh(k*H/2),-np.tanh(k*H/2),-2/np.sinh(k*H),2/np.tanh(k*H)])*1e9
    z=np.arange(4)
    ax.bar(z,q,width=.48,color=BLUE,alpha=.8,label="Volumes finis")
    ax.plot(z,q0,"o",ms=5,mfc="white",mec="black",label="Analytique")
    ax.axhline(0,color=".25",lw=.8); ax.set_xticks(z,labels)
    ax.set_ylabel(r"$Q'$ (nC/m)"); ax.legend(frameon=False,loc="upper left")
    ax.grid(axis="y",alpha=.25,lw=.5)
    return fig


def figures(solutions,rows):
    s=solutions[-1]
    return [("geometrie",geometry()),("maillage",stencil()),
            ("convergence",convergence(rows)),("potentiel",potential(s)),
            ("comparaison",comparison(s)),("champ",electric_field(s)),
            ("charges",charge_energy(rows))]


def panels(s):
    ex0,ey0=field_exact(s["X"],s["Y"])
    vmax=np.max(np.hypot(ex0,ey0))/1e3
    for z in (s["V"],s["U"]):
        fig,ax=plt.subplots(figsize=(3.6,2.65),layout="constrained")
        im=ax.imshow(z,extent=(0,100,0,60),origin="lower",cmap="viridis",
                     vmin=0,vmax=V0,interpolation="nearest")
        axes_map(ax)
        fig.colorbar(im,ax=ax,label="$V$ (V)",shrink=.88,pad=.04)
        yield fig
    j=np.argmin(np.abs(s["y"]-H/2)); x=s["x"]*1e3
    for which in (0,1):
        fig,ax=plt.subplots(figsize=(3.5,2.7),layout="constrained")
        if which==0:
            ax.plot(x,s["U"][j],color=".15",label="Analytique")
            ax.plot(x[::8],s["V"][j,::8],"o",mfc="white",mec=BLUE,ms=4,label="Volumes finis")
            ax.set_ylabel("$V$ (V)")
            ax.legend(frameon=False,loc="lower center",fontsize=9)
        else:
            ax.plot(x,1e3*(s["V"][j]-s["U"][j]),color=RED)
            ax.set_ylabel("$V_h-V$ (mV)")
        ax.set(xlabel="$x$ (mm)",xlim=(0,100))
        ax.grid(lw=.5,alpha=.3)
        yield fig
    for a,b in ((s["Ex"],s["Ey"]),(ex0,ey0)):
        fig,ax=plt.subplots(figsize=(3.6,2.65),layout="constrained")
        im=ax.imshow(np.hypot(a,b)/1e3,extent=(0,100,0,60),origin="lower",
                     cmap="magma",norm=Normalize(0,vmax),interpolation="nearest")
        q=(slice(5,None,12),slice(5,None,16))
        ax.quiver(s["X"][q]*1e3,s["Y"][q]*1e3,a[q]/1e3,b[q]/1e3,
                  color="white",scale=28,width=.006,headwidth=3.3)
        axes_map(ax)
        fig.colorbar(im,ax=ax,label=r"$|\vec{E}|$ (kV/m)",shrink=.88,pad=.04)
        yield fig


def export(solutions,rows,out):
    import csv
    out=Path(out); out.mkdir(parents=True,exist_ok=True)
    with (out/"convergence.csv").open("w",newline="",encoding="utf-8") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)
    with PdfPages(out/"figures.pdf") as pdf:
        for name,fig in figures(solutions,rows):
            fig.savefig(out/(name+".pdf"),bbox_inches="tight",dpi=300)
            pdf.savefig(fig,bbox_inches="tight",dpi=300)
            plt.close(fig)
    with PdfPages(out/"panels.pdf") as pdf:
        for fig in panels(solutions[-1]):
            pdf.savefig(fig,bbox_inches="tight",dpi=300)
            plt.close(fig)


if __name__=="__main__":
    solutions,rows=study()
    print_table(rows)
    export(solutions,rows,Path(__file__).resolve().parent/"results")
