"""Slab-view figure for the Laramide-type run (laramide_d3050).
Standalone: does not touch the three Andean runs.
Writes ~/post_out/t1_laramide/laramide_d3050_slab.png
"""
import os, re, time
import numpy as np
import pyvista as pv
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.tri as mtri
from matplotlib.colors import LogNorm
from matplotlib.patches import Rectangle

OUT  = os.path.expanduser("~/post_out/t1_laramide")
os.makedirs(OUT, exist_ok=True)

RUNS = [("laramide_d3050", "/mnt/home/3160334l/scratch/laramide_d3050")]

TIMES  = [0, 1, 2, 3, 4, 5, 7, 10]
YMAX   = 2000.0
VMIN, VMAX, CMAP = 1e18, 1e24, "viridis"
X0, X1, D0, D1 = 1500.0, 4500.0, 0.0, 1100.0
D_TICKS = [0, 200, 400, 600, 800, 1000, 1100]

TEST_ONE = False


def frames_of(D):
    txt = open(os.path.join(D, "solution.pvd")).read()
    return [(float(t), f) for t, f in
            re.findall(r'timestep="([^"]+)"[^>]*?file="([^"]+)"', txt)]


def nearest(frames, target):
    t = np.array([f[0] for f in frames]) / 1e6
    return int(np.argmin(np.abs(t - target)))


def load(D, rel, need=("viscosity", "C_1")):
    m = pv.read(os.path.join(D, rel))
    mt = m.triangulate()
    cells = np.asarray(mt.cells)
    if cells.size == 0 or cells[0] != 3:
        raise RuntimeError("unexpected cell type %r" % (cells[:1],))
    tris = cells.reshape(-1, 4)[:, 1:]
    pts = mt.points[:, :2] / 1e3
    data = {k: np.asarray(m.point_data[k], dtype=float) for k in need}
    return pts, tris, data


def inside_mask(pts, tris):
    cx = pts[tris, 0].mean(axis=1)
    cy = pts[tris, 1].mean(axis=1)
    depth = YMAX - cy
    return ~((cx < X0) | (cx > X1) | (depth < D0) | (depth > D1))


def draw_full(ax, pts, tris, data, t_myr, norm):
    tri = mtri.Triangulation(pts[:, 0], pts[:, 1], tris)
    ax.tripcolor(tri, data["viscosity"], shading="gouraud", cmap=CMAP, norm=norm)
    ax.set_xlim(0, 6000)
    ax.set_ylim(0, YMAX)
    ax.set_aspect("equal")
    ax.add_patch(Rectangle((X0, YMAX - D1), X1 - X0, D1 - D0,
                           fill=False, ec="red", lw=1.0))
    ax.set_title("%.0f Myr" % t_myr, fontsize=9)
    ax.set_xlabel("x (km)", fontsize=7)
    ax.tick_params(labelsize=6)


def draw_zoom(ax, pts, tris, data, norm):
    tri = mtri.Triangulation(pts[:, 0], pts[:, 1], tris)
    tri.set_mask(~inside_mask(pts, tris))
    ax.tripcolor(tri, data["viscosity"], shading="gouraud", cmap=CMAP, norm=norm)
    ax.tricontour(tri, data["C_1"], levels=[0.3], colors="white", linewidths=2.4)
    ax.tricontour(tri, data["C_1"], levels=[0.3], colors="black", linewidths=0.9)
    ax.set_xlim(X0, X1)
    ax.set_ylim(YMAX - D1, YMAX - D0)
    ax.set_aspect("equal")
    ax.set_xlabel("x (km)", fontsize=7)
    ax.tick_params(labelsize=6)
    ax.set_yticks([YMAX - d for d in D_TICKS])
    ax.set_yticklabels([str(d) for d in D_TICKS])


def main():
    times = TIMES[:1] if TEST_ONE else TIMES
    runs  = RUNS[:1] if TEST_ONE else RUNS

    for tag, D in runs:
        frames = frames_of(D)
        items = []
        for tgt in times:
            i = nearest(frames, tgt)
            t0 = time.time()
            pts, tris, data = load(D, frames[i][1])
            items.append((frames[i][0] / 1e6, pts, tris, data))
            print("  %s: %.1f Myr loaded (%.1fs)"
                  % (tag, items[-1][0], time.time() - t0), flush=True)

        norm = LogNorm(vmin=VMIN, vmax=VMAX)
        n = len(items)
        half = (n + 1) // 2
        rows = 4 if n > 1 else 2
        fig, axes = plt.subplots(rows, 5, figsize=(17, 6.4), layout="constrained")
        axes = np.atleast_2d(axes)

        for k, (t_myr, pts, tris, data) in enumerate(items):
            blk = 0 if k < half else 1
            col = k if blk == 0 else k - half
            draw_full(axes[blk * 2, col], pts, tris, data, t_myr, norm)
            draw_zoom(axes[blk * 2 + 1, col], pts, tris, data, norm)

        for ax in axes.ravel():
            if not ax.has_data():
                ax.axis("off")

        axes[0, 0].set_ylabel("full domain", fontsize=9)
        axes[1, 0].set_ylabel("depth (km)", fontsize=8)
        axes[2, 0].set_ylabel("full domain", fontsize=9)
        axes[3, 0].set_ylabel("depth (km)", fontsize=8)

        cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=CMAP),
                          ax=axes.ravel().tolist(), orientation="horizontal",
                          fraction=0.03, pad=0.03)
        cb.set_label("viscosity (Pa s)")
        fig.suptitle(tag + ": viscosity. Upper row of each block = full domain "
                     "(red box = zoom region); lower row = same region at true "
                     "scale with the C$_1$ = 0.3 contour", fontsize=11)
        name = "%s_slab.png" % tag
        fig.savefig(os.path.join(OUT, name), dpi=200, bbox_inches="tight")
        plt.close(fig)
        print("wrote", name, flush=True)


if __name__ == "__main__":
    main()
