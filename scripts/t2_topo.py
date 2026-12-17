import os, re, csv, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

# Haxby (GMT haxby.cpt, B. Haxby, LDEO) -- the standard bathymetry/topography map
_HAXBY = [
    (0.000000, 10, 0, 121), (0.032258, 40, 0, 150), (0.064516, 20, 5, 175),
    (0.096774, 0, 10, 200), (0.129032, 0, 25, 212), (0.161290, 0, 40, 224),
    (0.193548, 26, 102, 240), (0.225806, 13, 129, 248), (0.258065, 25, 175, 255),
    (0.290323, 50, 190, 255), (0.322581, 68, 202, 255), (0.354839, 97, 225, 240),
    (0.387097, 106, 235, 225), (0.419355, 124, 235, 200), (0.451613, 138, 236, 174),
    (0.483871, 172, 245, 168), (0.516129, 205, 255, 162), (0.548387, 223, 245, 141),
    (0.580645, 240, 236, 121), (0.612903, 247, 215, 104), (0.645161, 255, 189, 87),
    (0.677419, 255, 160, 69), (0.709677, 244, 117, 75), (0.741935, 238, 80, 78),
    (0.774194, 255, 90, 90), (0.806452, 255, 124, 124), (0.838710, 255, 158, 158),
    (0.870968, 245, 179, 174), (0.903226, 255, 196, 196), (0.935484, 255, 215, 215),
    (0.967742, 255, 235, 235), (1.000000, 255, 254, 253)]
HAXBY = LinearSegmentedColormap.from_list(
    "haxby", [(p, (r / 255.0, g / 255.0, b / 255.0)) for p, r, g, b in _HAXBY])
HAXBY.set_bad((0.85, 0.85, 0.85))

OUT  = os.path.expanduser("~/post_out/t2")
T3   = os.path.expanduser("~/post_out/t3")
os.makedirs(OUT, exist_ok=True)

# run one figure only, e.g.  python3 t2_topo.py B
ONLY = set(sys.argv[1:])

RUNS = [("crust1e19-full", "/mnt/home/3160334l/scratch/andes_FSp_final1"),
        ("crust1e20-full", "/mnt/home/3160334l/scratch/andes_FSp_final2"),
        ("crust1e19-m250", "/mnt/home/3160334l/scratch/andes_FSp_final3")]

TARGETS = [0, 1, 2, 3, 4, 5, 10, 20, 40, 60]

# Figure D: 1 Myr sampling around each run's trench-detection jump
ZOOM_TIMES = {"crust1e19-full": [0, 5, 10, 20, 21, 22, 23, 24, 30, 45, 60],
              "crust1e19-m250": [0, 5, 10, 20, 21, 22, 23, 24, 30, 45, 60],
              "crust1e20-full": [0, 5, 10, 13, 14, 15, 16, 20, 40, 60]}

def smooth(y, n=9):
    """NaN-safe running mean over n frames (edge padded)."""
    y = np.asarray(y, float)
    m = np.isfinite(y)
    if m.sum() < n:
        return y
    yi = np.interp(np.arange(len(y)), np.flatnonzero(m), y[m])
    yp = np.pad(yi, n // 2, mode="edge")
    return np.convolve(yp, np.ones(n) / n, mode="valid")


def medfilt(y, n=11):
    """NaN-safe running median: removes spikes but keeps steps."""
    y = np.asarray(y, float)
    m = np.isfinite(y)
    if m.sum() < n:
        return y
    yi = np.interp(np.arange(len(y)), np.flatnonzero(m), y[m])
    pad = n // 2
    yp = np.pad(yi, pad, mode="edge")
    out = np.empty_like(yi)
    for i in range(len(yi)):
        out[i] = np.median(yp[i:i + n])
    return out
XG      = np.linspace(0.0, 6000.0, 1201)
LEAD    = 300.0
PLAT_W  = 1500.0
XEND    = 4900.0
VMAP    = 4000.0
YLIM    = (-4000.0, 3500.0)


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


def topo_files(D):
    d = os.path.join(D, "dynamic_topography")
    out = []
    for f in os.listdir(d):
        m = re.search(r"(\d+)$", f)
        if m:
            out.append((int(m.group(1)), os.path.join(d, f)))
    return sorted(out)


def load_prof(path):
    """x (km), topography (m), sorted by x and de-duplicated."""
    a = np.loadtxt(path, comments="#", ndmin=2)
    x, eta = a[:, 0] / 1e3, a[:, 2]
    order = np.argsort(x, kind="mergesort")
    x, eta = x[order], eta[order]
    xu, inv, cnt = np.unique(x, return_inverse=True, return_counts=True)
    if cnt.max() > 1:
        s = np.zeros(xu.size)
        np.add.at(s, inv, eta)
        x, eta = xu, s / cnt
    return x, eta


def read_series(tag):
    """Plate boundary and trench position from the t3 series.

    The trench is *not* recomputed here: t2 and t3 must use the same
    definition, so the position is taken from the t3 CSV and only the depth
    is read from the profile at that position.
    """
    p = os.path.join(T3, "series_%s.csv" % tag)
    if not os.path.exists(p):
        return None, None, None
    a = np.genfromtxt(p, delimiter=",", names=True)
    return (a["time_Myr"], a["plate_boundary_x_km"], a["trench_x_km"],
            a["continent_east_km"])


store = {}
for tag, D in RUNS:
    steps, times = read_stats(os.path.join(D, "statistics"))
    files = topo_files(D)
    te, xe, xtr, xce = read_series(tag)
    if te is None:
        print("%s: no series CSV from t3 yet, falling back to a fixed window" % tag)
    print("%s: %d statistics rows, %d topography files" % (tag, len(steps), len(files)))

    Z     = np.full((len(files), XG.size), np.nan)
    tarr  = np.zeros(len(files))
    tdep  = np.full(len(files), np.nan)
    tx    = np.full(len(files), np.nan)
    tmean = np.full(len(files), np.nan)
    edge  = np.full(len(files), np.nan)
    bnd   = np.full(len(files), np.nan)
    prof  = {}

    for i, (step, path) in enumerate(files):
        x, eta = load_prof(path)
        t_myr = float(np.interp(step, steps, times))
        tarr[i] = t_myr
        Z[i] = np.interp(XG, x, eta)
        edge[i] = (float(np.interp(t_myr, te, xce)) if te is not None
                   else np.nan)
        bnd[i] = (float(np.interp(t_myr, te, xe)) if te is not None
                  else np.nan)

        if te is not None:
            xt = float(np.interp(t_myr, te, xtr))
            win = np.abs(XG - xt) <= 30.0
        else:
            win = (XG >= 2000.0) & (XG <= 3500.0)
        if not win.any():
            continue
        zs = np.convolve(Z[i], np.ones(5) / 5.0, mode="same")
        k = int(np.nanargmin(zs[win]))
        tx[i]   = XG[win][k]
        tdep[i] = zs[win][k]

        lo = tx[i] + LEAD
        hi = min(lo + PLAT_W, XEND)
        plat = (XG >= lo) & (XG <= hi)
        tmean[i] = float(np.nanmean(Z[i][plat])) if plat.any() else np.nan

        for tgt in sorted(set(TARGETS) | set(ZOOM_TIMES.get(tag, []))):
            if abs(t_myr - tgt) < 0.05 and tgt not in prof:
                prof[tgt] = (t_myr, x, eta, edge[i])

    store[tag] = dict(t=tarr, Z=Z, depth=tdep, x=tx, mean=tmean,
                      edge=edge, bnd=bnd, prof=prof)
    print("  continent edge: %.0f km at t=0  ->  %.0f km at t=60 Myr"
          % (edge[0], edge[-1]))

    csv_path = os.path.join(OUT, "topo_timeseries_%s.csv" % tag)
    with open(csv_path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["time_Myr", "trench_depth_m", "trench_x_km",
                    "mean_elev_OP_m", "continent_east_km"])
        w.writerows(zip(tarr, tdep, tx, tmean, edge))
    print("  wrote", csv_path)

if not ONLY or 'A' in ONLY:
    # ---------- Figure A ----------
    fig, axes = plt.subplots(2, 5, figsize=(16, 6), sharey=True, layout="constrained")
    for ax, tgt in zip(axes.ravel(), TARGETS):
        for tag, s in store.items():
            if tgt in s["prof"]:
                _, x, eta, e = s["prof"][tgt]
                ax.plot(x, eta, lw=1.0, label=tag)
        ex = [s["prof"][tgt][3] for s in store.values() if tgt in s["prof"]]
        if ex:
            ax.axvline(float(np.nanmean(ex)), color="0.45", lw=0.7, ls=":")
        ax.set_title("%.0f Myr" % tgt, fontsize=9)
        ax.set_xlim(0, 6000)
        ax.margins(y=0.06)
        ax.axhline(0.0, color="k", lw=0.4, alpha=0.5)
        ax.grid(alpha=0.3)
        ax.tick_params(labelsize=7)
    for ax in axes[1]:
        ax.set_xlabel("x (km)", fontsize=8)
    for ax in axes[:, 0]:
        ax.set_ylabel("topography (m)", fontsize=8)
    axes[0, 0].legend(frameon=False, fontsize=8)
    fig.suptitle("surface topography at ten times; dotted line = eastern edge "
                 "of the continental plate", fontsize=11)
    p = os.path.join(OUT, "topo_profiles.png")
    fig.savefig(p, dpi=180, bbox_inches="tight"); plt.close(fig)
    print("wrote", p)

# ---------- Figure B ----------
fig, axes = plt.subplots(1, 3, figsize=(14, 4.2), layout="constrained")
for ax, (tag, s) in zip(axes, store.items()):
    m = ax.pcolormesh(XG, s["t"], s["Z"], shading="auto", cmap=HAXBY,
                      vmin=-6000.0, vmax=4000.0)
    ax.contour(XG, s["t"], s["Z"], levels=[0, 500, 1000, 2000, 3000, 4000],
               colors="k", linewidths=0.25, alpha=0.45)
    ax.plot(s["bnd"], s["t"], color="k", lw=1.1, ls="--", label="plate boundary")
    ax.plot(s["x"], s["t"], color="magenta", lw=0.8, ls=":", label="trench (low)")
    ax.set_title(tag, fontsize=10)
    ax.set_xlabel("x (km)", fontsize=8)
    ax.set_ylim(0, 60)
    ax.tick_params(labelsize=7)
axes[0].set_ylabel("time (Myr)", fontsize=8)
cb = fig.colorbar(m, ax=axes, orientation="horizontal", fraction=0.05, pad=0.08,
                  label="topography (m)", extend="both")
axes[0].legend(frameon=False, fontsize=6.5, loc="lower left")
fig.suptitle("topography (x, t), Haxby colour map, linear scale -6 to +4 km; "
             "thin black lines every 0.5-1 km; dashed = plate boundary, "
             "dotted = detected topographic low", fontsize=10)
p = os.path.join(OUT, "topo_spacetime.png")
fig.savefig(p, dpi=180, bbox_inches="tight"); plt.close(fig)
print("wrote", p)

if not ONLY or 'C' in ONLY:
    # ---------- Figure C ----------
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(9, 6.5), sharex=True, layout="constrained")
    for tag, s in store.items():
        a1.plot(s["t"], smooth(medfilt(s["depth"], 11), 21), lw=1.0, label=tag)
        a2.plot(s["t"], smooth(medfilt(s["mean"], 11), 21),  lw=1.0, label=tag)
    a1.set_ylabel("trench depth (m)", fontsize=9)
    a2.set_ylabel("mean elevation, overriding plate (m)", fontsize=9)
    a2.set_xlabel("time (Myr)", fontsize=9)
    a1.set_xlim(0, 60)
    for ax in (a1, a2):
        ax.grid(alpha=0.3)
        ax.legend(frameon=False, fontsize=8)
        ax.tick_params(labelsize=8)
    fig.suptitle("trench depth and overriding-plate elevation (1.1 Myr median + 2.1 Myr mean) "
                 "(mean over a fixed 1500 km wide window, 300 km landward of the trench)",
                 fontsize=10)
    p = os.path.join(OUT, "topo_timeseries.png")
    fig.savefig(p, dpi=180, bbox_inches="tight"); plt.close(fig)
    print("wrote", p)

if not ONLY or 'D' in ONLY:
    # ---------- Figure D ----------
    ncol = max(len(v) for v in ZOOM_TIMES.values())
    fig, axes = plt.subplots(3, ncol, figsize=(2.35 * ncol, 7.6), sharey=True,
                             layout="constrained")
    for r, (tag, s) in enumerate(store.items()):
        times = ZOOM_TIMES.get(tag, TARGETS[:ncol])
        for c in range(ncol):
            ax = axes[r, c]
            if c >= len(times) or times[c] not in s["prof"]:
                ax.axis("off")
                continue
            t_myr, x, eta, e = s["prof"][times[c]]
            xt = float(np.interp(t_myr, s["t"], s["x"]))
            m = np.abs(x - xt) <= 300.0
            ax.plot(x[m], eta[m], lw=1.5, color="#1f3b73", zorder=3)
            ax.axvline(xt, color="#e01b24", lw=2.0, zorder=4)
            if c > 0:
                tp = s["prof"][times[c - 1]][0]
                xp = float(np.interp(tp, s["t"], s["x"]))
                ax.axvline(xp, color="#6b6b6b", lw=1.1, ls="--", zorder=2)
            ax.set_xlim(xt - 300.0, xt + 300.0)
            ax.axhline(0.0, color="k", lw=0.3, alpha=0.5)
            ax.grid(alpha=0.3)
            ax.tick_params(labelsize=6)
            ax.text(0.98, 0.04, "%d Myr" % times[c], transform=ax.transAxes,
                    ha="right", fontsize=7)
            if c == 0:
                ax.set_ylabel("%s\ntopography (m)" % tag, fontsize=7)
            if r == 2:
                ax.set_xlabel("x (km)", fontsize=7)
    fig.suptitle("trench region (+/-300 km): red = trench at this time; "
                 "grey dashed = trench at the previous sampled time", fontsize=10)
    p = os.path.join(OUT, "topo_zoom_steps.png")
    fig.savefig(p, dpi=180, bbox_inches="tight"); plt.close(fig)
    print("wrote", p)

