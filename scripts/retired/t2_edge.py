import os, re
import numpy as np
import pyvista as pv
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.tri as mtri
from matplotlib.colors import LogNorm

OUT  = os.path.expanduser("~/post_out/t2")
os.makedirs(OUT, exist_ok=True)

D    = "/mnt/home/3160334l/scratch/andes_FSp_final1"
YMAX = 2000.0
X0, X1, D0, D1 = 4000.0, 6000.0, 0.0, 200.0
D_TICKS = [0, 50, 100, 150, 200]
TIMES   = [0.0, 60.0]


def read_stats(path):
    steps, times = [], []
    for line in open(path):
        if line.startswith("#"):
            continue
        p = line.split()
        if len(p) < 17:
            continue
        steps.append(int(p[0]))
        times.append(float(p[1]) / 1e6)
    return np.array(steps), np.array(times)


def pvd_frames():
    txt = open(os.path.join(D, "solution.pvd")).read()
    return [(float(t), f) for t, f in
            re.findall(r'timestep="([^"]+)"[^>]*?file="([^"]+)"', txt)]


def load_topo(step):
    path = os.path.join(D, "dynamic_topography",
                        "dynamic_topography_top.%05d" % step)
    a = np.loadtxt(path, comments="#", ndmin=2)
    x, eta = a[:, 0] / 1e3, a[:, 2]
    o = np.argsort(x, kind="mergesort")
    x, eta = x[o], eta[o]
    xu, inv, cnt = np.unique(x, return_inverse=True, return_counts=True)
    if cnt.max() > 1:
        s = np.zeros(xu.size)
        np.add.at(s, inv, eta)
        x, eta = xu, s / cnt
    return x, eta


def step_x(x, eta, lo=4500.0, hi=6000.0):
    g = np.arange(lo, hi, 5.0)
    z = np.interp(g, x, eta)
    k = 10
    zs = np.convolve(z, np.ones(k) / k, mode="same")
    d = np.abs(np.diff(zs))
    return float(g[:-1][int(np.argmax(d))])


steps_arr, times_arr = read_stats(os.path.join(D, "statistics"))
frames = pvd_frames()

fig, axes = plt.subplots(2, 4, figsize=(16, 4.6), layout="constrained")
for row, t_myr in enumerate(TIMES):
    istep = int(steps_arr[int(np.argmin(np.abs(times_arr - t_myr)))])
    rel = frames[int(np.argmin(np.abs(
        np.array([f[0] for f in frames]) / 1e6 - t_myr)))][1]

    x, eta = load_topo(istep)
    xs = step_x(x, eta)
    print("t = %.0f Myr (step %d): steepest drop at x = %.0f km"
          % (t_myr, istep, xs))

    m  = pv.read(os.path.join(D, rel))
    mt = m.triangulate()
    tris = np.asarray(mt.cells).reshape(-1, 4)[:, 1:]
    pts  = mt.points[:, :2] / 1e3

    tri = mtri.Triangulation(pts[:, 0], pts[:, 1], tris)
    cx  = pts[tris, 0].mean(axis=1)
    cy  = pts[tris, 1].mean(axis=1)
    dep = YMAX - cy
    tri.set_mask((cx < X0) | (cx > X1) | (dep < D0) | (dep > D1))

    panels = [("C_1", dict(cmap="Oranges", vmin=0.0, vmax=1.0)),
              ("C_2", dict(cmap="Greens",  vmin=0.0, vmax=1.0)),
              ("C_3", dict(cmap="Blues",   vmin=0.0, vmax=1.0)),
              ("viscosity", dict(cmap="viridis",
                                 norm=LogNorm(vmin=1e18, vmax=1e24)))]
    for col, (name, kw) in enumerate(panels):
        ax = axes[row, col]
        v = np.asarray(m.point_data[name], dtype=float)
        pcm = ax.tripcolor(tri, v, shading="gouraud", **kw)
        ax.axvline(xs, color="red", lw=1.2, ls="--")
        ax.set_xlim(X0, X1)
        ax.set_ylim(YMAX - D1, YMAX - D0)
        ax.set_aspect("equal")
        ax.set_yticks([YMAX - d for d in D_TICKS])
        ax.set_yticklabels([str(d) for d in D_TICKS])
        ax.set_title("%.0f Myr  %s" % (t_myr, name), fontsize=9)
        ax.tick_params(labelsize=7)
        if row == 1:
            ax.set_xlabel("x (km)", fontsize=8)
        if col == 0:
            ax.set_ylabel("depth (km)", fontsize=8)
        fig.colorbar(pcm, ax=ax, fraction=0.046,
                     pad=0.02).ax.tick_params(labelsize=6)

    c1 = np.asarray(m.point_data["C_1"], dtype=float)
    c2 = np.asarray(m.point_data["C_2"], dtype=float)
    c3 = np.asarray(m.point_data["C_3"], dtype=float)
    near = pts[:, 1] > (YMAX - 100.0)
    for lo in (4000, 4500, 5000, 5500):
        sel = near & (pts[:, 0] >= lo) & (pts[:, 0] < lo + 500)
        if sel.any():
            print("   x %d-%d km (top 100 km): C_1=%.2f  C_2=%.2f  C_3=%.2f"
                  % (lo, lo + 500, (c1[sel] > 0.5).mean(),
                     (c2[sel] > 0.5).mean(), (c3[sel] > 0.5).mean()))

fig.suptitle("right-hand edge of the model: composition, viscosity and the "
             "topographic step (red dashed)", fontsize=12)
p = os.path.join(OUT, "t2_edge.png")
fig.savefig(p, dpi=200, bbox_inches="tight")
print("wrote", p)