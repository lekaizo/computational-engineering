# -*- coding: utf-8 -*-
# Reproducible linear-elasticity finite-volume benchmark.

from pathlib import Path
import csv
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve
import matplotlib
import matplotlib.pyplot as plt

L, H, T = 4., 1., 1.
E, NU, P = 200e9, .32, 1e6
C, I = H/2, T*H**3/12
MU, LA = E/(2*(1+NU)), E*NU/(1-NU**2)
B = P/(6*E*I)
OUT = Path('linear-elasticity-2d-results')
OUT.mkdir(exist_ok=True)


from matplotlib.colors import Normalize, TwoSlopeNorm
from matplotlib.ticker import MultipleLocator
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import Rectangle
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Libertinus Serif", "STIXGeneral", "DejaVu Serif"],
    "mathtext.fontset": "stix", "font.size": 11, "axes.labelsize": 11,
    "xtick.labelsize": 10, "ytick.labelsize": 10, "legend.fontsize": 10,
    "axes.linewidth": 0.8, "xtick.direction": "in", "ytick.direction": "in",
    "pdf.fonttype": 42, "savefig.facecolor": "white"
})
BLUE, RED, GRAY = "#174A7E", "#A62C2B", "#606060"
figures = []

def centered_figure_html(png_base64, name="Figure"):
    return (f'<div align="center" style="text-align:center; margin:0.65em auto;">'
            f'<img src="data:image/png;base64,{png_base64}" alt="{name}" '
            f'style="max-width:100%;height:auto;" /></div>')

def publish(fig, name):
    # PDF: vector axes/text; PNG: high-resolution preview.
    fig.savefig(OUT/f"{name}.pdf", bbox_inches="tight", dpi=300)
    fig.savefig(OUT/f"{name}.png", bbox_inches="tight", dpi=300)
    figures.append((name, fig))
    # In notebooks, render the same figure as in the PDF, centred.
    try:
        from IPython import get_ipython
        from IPython.display import HTML, display
        shell = get_ipython()
    except ImportError:
        shell = None
    if shell is not None and shell.__class__.__name__ == "ZMQInteractiveShell":
        from io import BytesIO
        from base64 import b64encode
        buf = BytesIO()
        fig.savefig(buf, format="png", dpi=100, bbox_inches="tight", facecolor="white")
        display(HTML(centered_figure_html(b64encode(buf.getvalue()).decode("ascii"), name)))
    else:
        plt.show()
    plt.close(fig)

fig,ax=plt.subplots(figsize=(6.30,2.45))
fig.subplots_adjust(left=.015,right=.985,bottom=.025,top=.975)
ax.set(xlim=(-1.00,6.42),ylim=(-1.29,1.20),aspect="equal")
ax.axis("off")
edge="#171717"
dim="#555555"
fs=9.5
def arrow(a,b,color=edge,lw=.8,style="-|>"):
    ax.annotate("",xy=b,xytext=a,
                arrowprops=dict(arrowstyle=style,color=color,lw=lw,
                                mutation_scale=10,shrinkA=0,shrinkB=0),
                annotation_clip=False)
def label(x,y,text,**kw):
    ax.text(x,y,text,fontsize=fs,**kw)

# Geometry, origin and coordinate directions.
ax.add_patch(Rectangle((0,-C),L,H,facecolor="#F7F7F7",
                       edgecolor=edge,lw=1.05,zorder=0))
ax.plot([0,L],[0,0],color=".68",ls=(0,(5,3)),lw=.65,zorder=1)
ax.plot([0,0],[-C,C],color=BLUE,lw=1.6)
ax.plot([0,0],[C,.86],color=BLUE,lw=.6)
arrow((0,0),(.68,0))
arrow((0,0),(0,.34))
label(.05,-.11,r"$O$")
label(.73,.04,r"$x$")
label(.045,.36,r"$y$")
label(2,.13,r"$\Omega$",ha="center",va="center")
label(2,-.20,r"$E,\nu$",ha="center",va="center")

# Boundary data and outward normals.
label(.04,.96,r"$\Gamma_D:\quad\vec{u}=\vec{g}(y)$",color=BLUE,ha="left")
label(2.0,.76,r"$\Gamma_N^+:\quad\sigma\vec{n}=\vec{0}$",ha="center")
label(2.0,-.78,r"$\Gamma_N^-:\quad\sigma\vec{n}=\vec{0}$",ha="center")
label(L,.96,r"$\Gamma_R$",ha="center")
n_x=3.30
arrow((n_x,C),(n_x,.82)); label(n_x+.055,.82,r"$\vec{n}^{+}$",va="center")
arrow((n_x,-C),(n_x,-.82)); label(n_x+.055,-.82,r"$\vec{n}^{-}$",va="center")
arrow((L,C-.04),(L+.34,C-.04))
label(L+.27,C+.08,r"$\vec{n}_R$",ha="center")
# Downward traction, with separated arrows and a common line of action.
for y0 in np.linspace(-.36,.36,5):
    length=.13*(1-(y0/C)**2)
    arrow((L+.055,y0+length/2),(L+.055,y0-length/2),BLUE,.85)
label(L+.10,-.68,r"$\sigma\vec{n}_R=\vec{p}(y)$",ha="left")

# Dimension lines with extension lines.
for yy in [-C,C]:
    ax.plot([-.66,-.07],[yy,yy],color=dim,lw=.55)
arrow((-.57,-C),(-.57,C),dim,.65,"<->")
label(-.66,0,r"$H=2c$",ha="right",va="center")
for xx in [0,L]:
    ax.plot([xx,xx],[-C-.07,-1.17],color=dim,lw=.55)
arrow((0,-1.08),(L,-1.08),dim,.65,"<->")
label(L/2,-1.13,r"$L$",ha="center",va="top")

# Magnitude of the imposed parabolic traction, in a separate local diagram.
x0=4.99
qwidth=.64
yplot=np.linspace(-C,C,301)
q=x0+qwidth*(1-(yplot/C)**2)
ax.fill_betweenx(yplot,x0,q,color=BLUE,alpha=.09,zorder=0)
ax.plot(q,yplot,color=BLUE,lw=1.15)
arrow((x0,-C-.11),(x0,C+.18))
arrow((x0,0),(x0+qwidth+.21,0))
label(x0,C+.24,r"$y$",ha="center")
label(x0-.045,C,r"$c$",ha="right",va="center")
label(x0-.045,-C,r"$-c$",ha="right",va="center")
label(x0+qwidth+.25,0,r"$|p_y|$",va="center")
ax.plot([x0+qwidth,x0+qwidth],[0,-.15],color=".5",lw=.5)
label(x0+qwidth,-.20,r"$\frac{Pc^2}{2I}$",ha="center",va="top")
label(x0+.17,-.94,r"$|p_y(y)|=\frac{P}{2I}(c^2-y^2)$",ha="center")
publish(fig,"01_geometry")

def exact(x, y):
    return (B*y*(3*x*(2*L-x)+(2+NU)*(y*y-C*C)),
            -B*(x*x*(3*L-x)+3*NU*(L-x)*y*y+(4+5*NU)*C*C*x))

def exact_stress(x, y):
    return P*(L-x)*y/I, np.zeros_like(x+y), P*(y*y-C*C)/(2*I)


print(f"Déplacement exact au milieu du bord droit : {1e3*exact(L,0.)[1]:.6f} mm")
print(f"Contrainte normale maximale en valeur absolue : {P*L*C/I/1e6:.2f} MPa")

def gradient_weights(i, n, h):
    if i == 0:
        return [(0,-1.5/h),(1,2/h),(2,-.5/h)]
    if i == n-1:
        return [(n-3,.5/h),(n-2,-2/h),(n-1,1.5/h)]
    return [(i-1,-.5/h),(i+1,.5/h)]

def solve(ny):
    nx = int(round(L/H*ny))
    hx, hy = L/nx, H/ny
    x, y = (np.arange(nx)+.5)*hx, -C+(np.arange(ny)+.5)*hy
    X, Y = np.meshgrid(x,y)
    n = nx*ny
    rows, cols, values = [], [], []
    rhs = np.zeros(2*n)
    def k(i,j): return j*nx+i
    def dx(i,j): return [(k(a,j), w) for a,w in gradient_weights(i,nx,hx)]
    def dy(i,j): return [(k(i,a), w) for a,w in gradient_weights(j,ny,hy)]
    def put(row, component, stencil, factor):
        for a,w in stencil:
            rows.append(row); cols.append(component*n+a); values.append(factor*w)
    def face(a,b,terms,area):
        # Each shared face contributes equal and opposite forces.
        for component, source, stencil, factor in terms:
            put(component*n+a,source,stencil,-area*factor)
            put(component*n+b,source,stencil, area*factor)
    for j in range(ny):
        for i in range(nx):
            a = k(i,j)
            if i < nx-1:
                b = k(i+1,j)
                normal = [(a,-1/hx),(b,1/hx)]
                tan = [(idx,w/2) for idx,w in dy(i,j)+dy(i+1,j)]
                face(a,b,[(0,0,normal,LA+2*MU),(0,1,tan,LA),
                          (1,0,tan,MU),(1,1,normal,MU)],T*hy)
            if j < ny-1:
                b = k(i,j+1)
                normal = [(a,-1/hy),(b,1/hy)]
                tan = [(idx,w/2) for idx,w in dx(i,j)+dx(i,j+1)]
                face(a,b,[(0,0,normal,MU),(0,1,tan,MU),
                          (1,0,tan,LA),(1,1,normal,LA+2*MU)],T*hx)
            if i == 0:
                gx,gy = exact(0.,y[j])
                gxp = B*(2+NU)*(3*y[j]**2-C*C)
                gyp = -6*B*NU*L*y[j]
                put(a,0,[(a,2/hx)],T*hy*(LA+2*MU))
                put(n+a,1,[(a,2/hx)],T*hy*MU)
                rhs[a] += T*hy*((LA+2*MU)*2*gx/hx-LA*gyp)
                rhs[n+a] += T*hy*(MU*2*gy/hx-MU*gxp)
            if i == nx-1:
                # Exact integral of the parabolic end traction.
                tau = P/(2*I)*(y[j]**2+hy**2/12-C*C)
                rhs[n+a] += T*hy*tau
    A = coo_matrix((values,(rows,cols)),shape=(2*n,2*n)).tocsr()
    U = spsolve(A,rhs).reshape(2,ny,nx)
    if not np.all(np.isfinite(U)):
        raise RuntimeError("Non-finite displacement")
    ux, uy = U
    ue = np.array(exact(X,Y))
    err = U-ue
    l2 = np.sqrt(hx*hy*np.sum(err**2))
    h1 = np.sqrt(hy/hx*np.sum(np.diff(err,axis=2)**2)
                 +hx/hy*np.sum(np.diff(err,axis=1)**2)
                 +2*hy/hx*np.sum(err[:,:,0]**2))
    ux_y,ux_x = np.gradient(ux,hy,hx,edge_order=2)
    uy_y,uy_x = np.gradient(uy,hy,hx,edge_order=2)
    stress = np.array([(LA+2*MU)*ux_x+LA*uy_y,
                       LA*ux_x+(LA+2*MU)*uy_y,MU*(ux_y+uy_x)])
    ref_stress = np.array(exact_stress(X,Y))
    gx,gy = exact(0.,y)
    gxp = B*(2+NU)*(3*y*y-C*C)
    gyp = -6*B*NU*L*y
    tx = -((LA+2*MU)*2*(ux[:,0]-gx)/hx+LA*gyp)
    ty = -MU*(2*(uy[:,0]-gy)/hx+gxp)
    rx,ry = T*hy*np.array([tx.sum(),ty.sum()])
    mz = -T*hy*np.sum(y*tx)
    metrics = dict(nx=nx,ny=ny,cells=n,h=np.hypot(hx,hy),
        l2=l2,l2_relative=l2/np.sqrt(hx*hy*np.sum(ue**2)),h1=h1,
        stress_relative=np.linalg.norm(stress-ref_stress)/np.linalg.norm(ref_stress),
        residual=np.linalg.norm(A@U.ravel()-rhs)/np.linalg.norm(rhs),
        rx=rx,ry=ry,moment=mz, uy_min=uy.min())
    return X,Y,U,ue,stress,ref_stress,metrics

results=[]
for ny in (4,8,16,32):
    data=solve(ny)
    m=data[-1]
    if results:
        for key in ("l2","h1"):
            m["order_"+key]=np.log(results[-1][key]/m[key])/np.log(results[-1]["h"]/m["h"])
    else:
        m.update(order_l2="",order_h1="")
    results.append(m)

with (OUT/"convergence.csv").open("w",newline="",encoding="utf-8") as f:
    writer=csv.DictWriter(f,fieldnames=list(results[0]))
    writer.writeheader()
    writer.writerows(results)

print(f"{'Maillage':>10} {'N':>6} {'h (m)':>10} {'E0 (m²)':>12} {'E1 (m)':>12} {'p0':>7} {'p1':>7} {'E0 rel. (%)':>13}")
for r in results:
    p0=f"{r['order_l2']:.3f}" if r["order_l2"]!="" else "—"
    p1=f"{r['order_h1']:.3f}" if r["order_h1"]!="" else "—"
    print(f"{r['nx']:>4}×{r['ny']:<5} {r['cells']:>6} {r['h']:10.5f} {r['l2']:12.4e} {r['h1']:12.4e} {p0:>7} {p1:>7} {100*r['l2_relative']:13.5f}")

h=np.array([r["h"] for r in results])
e0=np.array([r["l2"] for r in results])
e1=np.array([r["h1"] for r in results])
fig, ax=plt.subplots(figsize=(4.55,3.45),layout="constrained")
ax.loglog(h,e0,"o--",mfc="white",mec=RED,color=RED,lw=1.4,label=r"$E_0\ (\mathrm{m}^2)$")
ax.loglog(h,e1,"s:",mfc="white",mec="black",color="black",lw=1.4,label=r"$E_1\ (\mathrm{m})$")
ax.loglog(h,1.2e-3*h,color="#29763B",lw=1.1,label=r"$\mathcal{O}(h)$")
ax.loglog(h,2e-3*h**2,color=BLUE,lw=1.1,label=r"$\mathcal{O}(h^2)$")
ax.set(xlabel=r"$h$ (m)",ylabel="Erreur absolue",xlim=(.037,.43))
ax.set_xticks(h[::-1], [f"{v:.4f}" for v in h[::-1]])
ax.grid(which="both",ls=":",color=".82",lw=.6)
ax.tick_params(which="both",top=True,right=True)
ax.legend(loc="upper left",frameon=True,edgecolor=".7",fancybox=False)
publish(fig,"02_convergence")

X,Y,U,ue,S,Se,m=data
extent=(0,L,-C,C)

def domain(ax, xlabel=True):
    ax.set(xlim=(0,L),ylim=(-C,C),aspect="equal",ylabel=r"$y$ (m)")
    ax.xaxis.set_major_locator(MultipleLocator(1))
    ax.yaxis.set_major_locator(MultipleLocator(.5))
    ax.tick_params(top=True,right=True)
    if xlabel:
        ax.set_xlabel(r"$x$ (m)")
    else:
        ax.tick_params(labelbottom=False)

def map_field(fig,ax,values,cmap,norm,label,ticks=None,xlabel=True):
    im=ax.imshow(values,extent=extent,origin="lower",interpolation="nearest",
                 cmap=cmap,norm=norm,aspect="equal",rasterized=True)
    domain(ax,xlabel)
    cax=ax.inset_axes([1.025,0,.020,1])
    cb=fig.colorbar(im,cax=cax,ticks=ticks)
    cb.set_label(label)
    cb.ax.tick_params(direction="out")
    return im

ux,uy=U*1e3
uabs=np.abs(ux).max()
fig,axs=plt.subplots(2,1,figsize=(6.05,3.40))
fig.subplots_adjust(left=.105,right=.86,top=.90,bottom=.13,hspace=.43)
map_field(fig,axs[0],ux,"RdBu_r",TwoSlopeNorm(0,vmin=-uabs,vmax=uabs),
          r"$u_x$ (mm)",xlabel=False)
map_field(fig,axs[1],uy,"viridis",Normalize(vmin=min(-1.35,uy.min()),vmax=0),r"$u_y$ (mm)")
axs[0].set_title("(a) Composante longitudinale",loc="left")
axs[1].set_title("(b) Composante verticale",loc="left")
publish(fig,"03_displacements")

factor=100
xd,yd=X+factor*U[0],Y+factor*U[1]
fig,ax=plt.subplots(figsize=(6.05,2.35),layout="constrained")
ax.plot([0,L,L,0,0],[-C,-C,C,C,-C],color=GRAY,ls="--",lw=1,
        label="Contour initial")
for j in np.unique(np.r_[np.arange(0,m["ny"],4),m["ny"]-1]):
    ax.plot(xd[j],yd[j],color=BLUE,lw=.7)
for i in np.unique(np.r_[np.arange(0,m["nx"],4),m["nx"]-1]):
    ax.plot(xd[:,i],yd[:,i],color=BLUE,lw=.7)
ax.plot([],[],color=BLUE,label="Centres déformés (×100)")
ax.set(xlim=(-.08,L+.08),ylim=(-.66,.55),aspect="equal",xlabel=r"$x$ (m)",ylabel=r"$y$ (m)")
ax.xaxis.set_major_locator(MultipleLocator(1))
ax.legend(loc="lower center",bbox_to_anchor=(.5,1.02),ncol=2,frameon=False)
publish(fig,"04_deformed_centres")

j=m["ny"]//2
x=X[j]
yy=Y[j,0]
xx=np.linspace(x[0],x[-1],300)
ix=np.arange(0,m["nx"],max(1,m["nx"]//24))
fig,axs=plt.subplots(1,2,figsize=(6.05,2.65),layout="constrained")
axs[0].plot(xx,1e3*exact(xx,yy)[1],color="black",lw=1.4,label="Analytique")
axs[0].plot(x[ix],1e3*U[1,j,ix],"o",ms=4,mfc="white",mec=BLUE,label="Volumes finis")
axs[0].set(ylabel=r"$u_y$ (mm)",title="(a) Comparaison")
axs[0].legend(loc="lower left",frameon=False)
axs[1].axhline(0,color=GRAY,ls="--",lw=.7)
axs[1].plot(x,1e6*(U[1,j]-ue[1,j]),color=BLUE,lw=1.4)
axs[1].set(ylabel=r"$u_y^{\mathrm{VF}}-u_y^{\mathrm{ex}}$ ($\mu$m)",title="(b) Écart signé")
for ax in axs:
    ax.set(xlim=(0,L),xlabel=r"$x$ (m)")
    ax.xaxis.set_major_locator(MultipleLocator(1))
    ax.grid(alpha=.18)
    ax.set_axisbelow(True)
    ax.tick_params(top=True,right=True)
print(f"Rangée de comparaison : y = {yy:.6f} m")
publish(fig,"05_comparison")

def von_mises(s):
    return np.sqrt(s[0]**2-s[0]*s[1]+s[1]**2+3*s[2]**2)
num,ref=von_mises(S)/1e6,von_mises(Se)/1e6
delta=1e3*(num-ref)
vmax=max(1.,np.ceil(np.abs(delta).max()))
fig,axs=plt.subplots(3,1,figsize=(6.05,4.85))
fig.subplots_adjust(left=.105,right=.86,top=.94,bottom=.095,hspace=.43)
map_field(fig,axs[0],num,"magma",Normalize(0,24),r"$\sigma_{\mathrm{VM}}$ (MPa)",ticks=[0,4,8,12,16,20,24],xlabel=False)
map_field(fig,axs[1],ref,"magma",Normalize(0,24),r"$\sigma_{\mathrm{VM}}$ (MPa)",ticks=[0,4,8,12,16,20,24],xlabel=False)
map_field(fig,axs[2],delta,"RdBu_r",TwoSlopeNorm(0,vmin=-vmax,vmax=vmax),r"$\Delta\sigma_{\mathrm{VM}}$ (kPa)")
for ax,title in zip(axs,["(a) Volumes finis","(b) Solution analytique","(c) Écart signé"]):
    ax.set_title(title,loc="left")
publish(fig,"06_von_mises")

moment_error=abs(m["moment"]-P*L)/(P*L)
print(f"Résidu relatif du système : {m['residual']:.3e}")
print(f"Réaction horizontale : {m['rx']:.6e} N")
print(f"Réaction verticale : {m['ry']/1e6:.9f} MN (attendu : {P/1e6:.3f})")
print(f"Moment de réaction : {m['moment']/1e6:.6f} MN·m (attendu : {P*L/1e6:.3f})")
print(f"Erreur relative du moment : {100*moment_error:.4f} %")
print(f"Erreur relative L2 des déplacements : {100*m['l2_relative']:.4f} %")
print(f"Erreur relative des trois composantes de contrainte : {100*m['stress_relative']:.4f} %")
print(f"Déplacement vertical minimal aux centres : {1e3*m['uy_min']:.6f} mm")
assert m["residual"] < 1e-9
assert abs(m["rx"])/P < 1e-8 and abs(m["ry"]-P)/P < 1e-8
assert all(b["l2"]<a["l2"] and b["h1"]<a["h1"] for a,b in zip(results,results[1:]))
print("Vérifications numériques : OK")

with PdfPages(OUT/"figures.pdf") as pdf:
    for name, fig in figures:
        pdf.savefig(fig,bbox_inches="tight",dpi=300)
