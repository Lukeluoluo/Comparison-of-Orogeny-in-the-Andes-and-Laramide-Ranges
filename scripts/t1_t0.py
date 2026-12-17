import os, re
import numpy as np
import pyvista as pv
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.tri as mtri

OUT  = os.path.expanduser("~/post_out/t1")
os.makedirs(OUT, exist_ok=True)
D    = "/mnt/home/3160334l/scratch/andes_FSp_final1"
YMAX = 2000.0
X0, X1, D0, D1 = 1500.0, 4500.0, 0.0, 1100.0
D_TICKS = [0, 200, 400, 600, 800, 1000, 1100]

txt = open(os.path.join(D, "solution.pvd")).read()
rel = re.findall(r'timestep="([^"]+)"[^>]*?file="([^"]+)"', txt)[0][1]
m   = pv.read(os.path.join(D, rel))
mt  = m.triangulate()
tris = np.asarray(mt.cells).reshape(-1, 4)[:, 1:]
pts  = mt.points[:, :2] / 1e3

tri = mtri.Triangulation(pts[:, 0], pts[:, 1], tris)
cx  = pts[tris, 0].mean(axis=1)
cy  = pts[tris, 1].mean(axis=1)
dep = YMAX - cy
tri.set_mask((cx < X0) | (cx > X1) | (dep < D0) | (dep > D1))

PANELS = [
    ("T",   "temperature (K)",  dict(cmap="inferno", vmin=273.0,  vmax=1650.0)),
    ("C_1", "C_1 (weak crust)", dict(cmap="Oranges", vmin=0.0,   vmax=1.0)),
    ("C_2", "C_2",              dict(cmap="Greens",  vmin=0.0,   vmax=1.0)),
    ("C_3", "C_3",              dict(cmap="Blues",   vmin=0.0,   vmax=1.0)),
]

fig, axes = plt.subplots(1, 4, figsize=(17, 3.2), layout="constrained")
for ax, (name, label, kw) in zip(axes, PANELS):
    v = np.asarray(m.point_data[name], dtype=float)
    pcm = ax.tripcolor(tri, v, shading="gouraud", **kw)
    ax.set_xlim(X0, X1)
    ax.set_ylim(YMAX - D1, YMAX - D0)
    ax.set_aspect("equal")
    ax.set_yticks([YMAX - d for d in D_TICKS])
    ax.set_yticklabels([str(d) for d in D_TICKS])
    ax.set_title(label, fontsize=10)
    ax.set_xlabel("x (km)", fontsize=8)
    ax.tick_params(labelsize=7)
    fig.colorbar(pcm, ax=ax, fraction=0.046, pad=0.02).ax.tick_params(labelsize=7)

axes[0].set_ylabel("depth (km)", fontsize=8)
fig.suptitle("initial condition, t = 0 Myr  (inset window, true scale)", fontsize=12)
p = os.path.join(OUT, "t0_T_composition.png")
fig.savefig(p, dpi=200, bbox_inches="tight")
print("wrote", p)