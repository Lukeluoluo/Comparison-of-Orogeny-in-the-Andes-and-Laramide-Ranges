import os, re, time
import numpy as np
import pyvista as pv
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.tri as mtri
from matplotlib.colors import LogNorm

OUT      = os.path.expanduser("~/post_out")
os.makedirs(OUT, exist_ok=True)

ZOOM_KM  = 150                         # top window for the zoom figures
TARGETS  = [0, 5, 10, 20, 40, 60]      # Myr

RUNS = [
    ("final1", "/mnt/home/3160334l/scratch/andes_FSp_final1", "final1 (C1 = 1e19 Pa s)"),
    ("final2", "/mnt/home/3160334l/scratch/andes_FSp_final2", "final2 (C1 = 1e20 Pa s)"),
]

FIELDS = {
    "viscosity": dict(label="log10 viscosity (Pa s)", log=True,  vmin=1e18, vmax=1e24),
    "density":   dict(label="density (kg/m3)",        log=False, vmin=3160, vmax=3430),
    "T":         dict(label="temperature (K)",        log=False, vmin=270,  vmax=1610),
}


def read_frames(D):
    txt = open(os.path.join(D, "solution.pvd")).read()
    return [(float(t), f) for t, f in
            re.findall(r'timestep="([^"]+)"[^>]*?file="([^"]+)"', txt)]


def triangulate(m):
    """Convert the quad mesh into a matplotlib Triangulation (2 triangles per cell)."""
    mt = m.triangulate()
    cells = np.asarray(mt.cells)
    if cells.size == 0 or cells[0] != 3:
        raise RuntimeError("unexpected cell type %r" % (cells[:1],))
    return mt.points, cells.reshape(-1, 4)[:, 1:]


def draw(D, frames, sel, field, cfg, run_label, outdir, fname, zoom):
    ncol = 3
    nrow = int(np.ceil(len(sel) / float(ncol)))
    fig, axes = plt.subplots(nrow, ncol, figsize=(15, 7.0 if zoom else 6.5))
    axes = np.atleast_1d(axes).ravel()

    pcm = None
    for k, (ax, i) in enumerate(zip(axes, sel)):
        t0 = time.time()
        t_myr, rel = frames[i]
        m = pv.read(os.path.join(D, rel))
        pts, tris = triangulate(m)
        v = np.asarray(m.point_data[field], dtype=float)

        tri = mtri.Triangulation(pts[:, 0] / 1e3, pts[:, 1] / 1e3, tris)
        norm = LogNorm(vmin=cfg["vmin"], vmax=cfg["vmax"]) if cfg["log"] else None
        pcm = ax.tripcolor(
            tri, v, shading="gouraud", cmap="viridis", norm=norm,
            vmin=None if norm else cfg["vmin"],
            vmax=None if norm else cfg["vmax"],
        )

        ax.set_xlim(0, 6000)
        if zoom:
            ax.set_ylim(2000 - ZOOM_KM, 2000)
            ax.set_aspect("auto")
        else:
            ax.set_ylim(0, 2000)
            ax.set_aspect("equal")

        if k % ncol == 0:
            ax.set_ylabel("top %d km" % ZOOM_KM if zoom else "y (km)")
        if k >= ncol * (nrow - 1):
            ax.set_xlabel("x (km)")

        ax.set_title("%.0f Myr" % (t_myr / 1e6), fontsize=10)
        print("  %5.1f Myr  tris=%d  %.1fs" % (t_myr / 1e6, len(tris), time.time() - t0))

    for ax in axes[len(sel):]:
        ax.axis("off")

    cb = fig.colorbar(pcm, ax=axes.tolist(), orientation="horizontal",
                      fraction=0.05, pad=0.09)
    cb.set_label(cfg["label"])
    fig.suptitle(run_label + " - " + field + ("  (top zoom)" if zoom else ""),
                 fontsize=12)

    path = os.path.join(outdir, fname)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("wrote", path)


if __name__ == "__main__":
    t_start = time.time()
    for tag, D, label in RUNS:
        outdir = os.path.join(OUT, "snap_" + tag)
        os.makedirs(outdir, exist_ok=True)
        frames = read_frames(D)
        times_myr = np.array([t for t, _ in frames]) / 1e6
        sel = [int(np.argmin(np.abs(times_myr - tgt))) for tgt in TARGETS]
        print("\n%s: %d frames, selecting %s" % (tag, len(frames),
              ["%.1f Myr -> %d" % (TARGETS[i], sel[i]) for i in range(len(sel))]))

        for field, cfg in FIELDS.items():
            draw(D, frames, sel, field, cfg, label, outdir,
                 "snapshot_%s.png" % field, zoom=False)
            draw(D, frames, sel, field, cfg, label, outdir,
                 "snapshot_%s_zoom.png" % field, zoom=True)
    print("\ntotal %.1fs" % (time.time() - t_start))