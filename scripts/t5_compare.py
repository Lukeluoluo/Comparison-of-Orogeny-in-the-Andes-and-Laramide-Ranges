"""3 runs x 4 times comparison panel (zoom region only, true scale).

Rows    : crust1e19-full (weak crust) / crust1e20-full (strong crust) /
          crust1e19-m250 (weak crust that becomes mantle below 250 km)
Columns : 3, 10, 40, 60 Myr

Colour = viscosity, black/white line = C_1 = 0.3 contour.
Each panel is annotated with dip / tip / flat read from ~/post_out/t3/series_<tag>.csv
(skipped silently if the CSV is not there).

Run on the cluster:  python3 t5_compare.py
Writes:              ~/post_out/t5/compare_3runs.png
"""
import os, re
import numpy as np
import pyvista as pv
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.tri as mtri
from matplotlib.colors import LogNorm

OUT = os.path.expanduser("~/post_out/t5")
os.makedirs(OUT, exist_ok=True)

RUNS = [("crust1e19-full", "/mnt/home/3160334l/scratch/andes_FSp_final1",
         "C$_1$ = 1e19\n(weak crust)"),
        ("crust1e20-full", "/mnt/home/3160334l/scratch/andes_FSp_final2",
         "C$_1$ = 1e20\n(strong crust)"),
        ("crust1e19-m250", "/mnt/home/3160334l/scratch/andes_FSp_final3",
         "C$_1$ = 1e19,\nbecomes mantle below 250 km")]

TIMES = [3, 10, 40, 60]
YMAX, VMIN, VMAX = 2000.0, 1e18, 1e24
X0, X1, D0, D1 = 1500.0, 4500.0, 0.0, 1100.0


def frames_of(D):
    txt = open(os.path.join(D, "solution.pvd")).read()
    return [(float(t), f) for t, f in
            re.findall(r'timestep="([^"]+)"[^>]*?file="([^"]+)"', txt)]


def nearest(frames, target):
    t = np.array([f[0] for f in frames]) / 1e6
    return int(np.argmin(np.abs(t - target)))


def series(tag, t):
    p = os.path.expanduser("~/post_out/t3/series_%s.csv" % tag)
    if not os.path.exists(p):
        return None
    d = np.genfromtxt(p, delimiter=",", names=True)
    i = int(np.argmin(np.abs(d["time_Myr"] - t)))
    return d["dip_50_150_deg"][i], d["slab_tip_km"][i], d["flat_len_km"][i]


def main():
    fig, axes = plt.subplots(3, 4, figsize=(15.5, 10.2), sharex=True, sharey=True,
                             layout="constrained")
    norm = LogNorm(vmin=VMIN, vmax=VMAX)

    for i, (tag, D, label) in enumerate(RUNS):
        frames = frames_of(D)
        for j, tgt in enumerate(TIMES):
            ax = axes[i, j]
            k = nearest(frames, tgt)
            print("  %s: %.1f Myr" % (tag, frames[k][0] / 1e6), flush=True)
            m = pv.read(os.path.join(D, frames[k][1])).triangulate()
            cells = np.asarray(m.cells)
            tris = cells.reshape(-1, 4)[:, 1:]
            pts = m.points[:, :2] / 1e3
            cx, cy = pts[tris, 0].mean(1), pts[tris, 1].mean(1)
            depth = YMAX - cy
            tri = mtri.Triangulation(pts[:, 0], pts[:, 1], tris)
            tri.set_mask((cx < X0) | (cx > X1) | (depth < D0) | (depth > D1))

            ax.tripcolor(tri, np.asarray(m.point_data["viscosity"], float),
                         shading="gouraud", cmap="viridis", norm=norm)
            c1 = np.asarray(m.point_data["C_1"], float)
            ax.tricontour(tri, c1, levels=[0.3], colors="white", linewidths=2.0)
            ax.tricontour(tri, c1, levels=[0.3], colors="black", linewidths=0.8)

            ax.set_xlim(X0, X1)
            ax.set_ylim(YMAX - D1, YMAX - D0)
            ax.set_aspect("equal")
            ax.tick_params(labelsize=7)
            if i == 0:
                ax.set_title("%d Myr" % tgt, fontsize=12)
            if j == 0:
                ax.set_ylabel(label + "\ndepth (km)", fontsize=8)
            s = series(tag, frames[k][0] / 1e6)
            if s:
                dip, tip, flat = s
                txt = "dip %.0f°   tip %.0f km" % (dip, tip)
                if np.isfinite(flat):
                    txt += "   flat %.0f km" % flat
                ax.text(0.02, 0.04, txt, transform=ax.transAxes, fontsize=6.5,
                        bbox=dict(fc="white", ec="0.4", lw=0.5, alpha=0.85))

    cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap="viridis"),
                      ax=axes.ravel().tolist(), orientation="horizontal",
                      fraction=0.035, pad=0.02)
    cb.set_label("viscosity (Pa s)")
    fig.suptitle("Andean end-member series — weak crust (1e19) vs strong crust (1e20) "
                 "vs weak crust removed below 250 km\n"
                 "zoom of the red box, true scale; black line = C$_1$ = 0.3 contour",
                 fontsize=11)
    path = os.path.join(OUT, "compare_3runs.png")
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("wrote", path, flush=True)


if __name__ == "__main__":
    main()
