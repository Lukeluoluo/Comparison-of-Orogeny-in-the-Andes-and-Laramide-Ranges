"""Decoupling between the overriding plate and the asthenosphere (every 1 Myr).

For each run and each Myr from 0 to 60, average the horizontal velocity vx in
three depth bands, in the window 300-1500 km landward of the trench:
    plate   0-110 km
    shallow 110-260 km (asthenosphere right below the plate)
    deep    260-400 km

Outputs in ~/post_out/t7:
    decoupling_<tag>.csv       time, vx_plate, vx_shallow, vx_deep, dv (plate-shallow)
    t7_decoupling.png          2 x 3 panels: velocities (top), relative velocity (bottom)
"""
import os
import re
import csv
import numpy as np
import pyvista as pv
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator

T3 = os.path.expanduser("~/post_out/t3")
OUT = os.path.expanduser("~/post_out/t7")
os.makedirs(OUT, exist_ok=True)

RUNS = {
    "crust1e19-full": "/mnt/home/3160334l/scratch/andes_FSp_final1",
    "crust1e20-full": "/mnt/home/3160334l/scratch/andes_FSp_final2",
    "crust1e19-m250": "/mnt/home/3160334l/scratch/andes_FSp_final3",
}
COLOR = {"crust1e19-full": "#1f6fb4", "crust1e20-full": "#c0392b",
         "crust1e19-m250": "#2e8b57"}
BANDS = [(0.0, 110.0), (110.0, 260.0), (260.0, 400.0)]
TIMES = np.arange(0.0, 61.0, 1.0)


def read_series(tag):
    t, x = [], []
    for row in csv.DictReader(open(os.path.join(T3, "series_%s.csv" % tag))):
        t.append(float(row["time_Myr"]))
        x.append(float(row["trench_x_km"]))
    return np.array(t), np.array(x)


def frames(pvd):
    txt = open(pvd, encoding="utf-8", errors="ignore").read()
    return [(float(a) / 1e6, b) for a, b in
            re.findall(r'timestep="([^"]+)"[^>]*?file="([^"]+)"', txt)]


res = {}
for tag, D in RUNS.items():
    te, xe = read_series(tag)
    fr = frames(os.path.join(D, "solution.pvd"))
    tt, vp, vs, vd = [], [], [], []
    for t0 in TIMES:
        t, f = min(fr, key=lambda r: abs(r[0] - t0))
        xt = float(np.interp(t, te, xe))
        m = pv.read(os.path.join(D, f))
        vx = np.asarray(m.point_data["velocity"])[:, 0]
        x = m.points[:, 0] / 1e3
        d = (2000e3 - m.points[:, 1]) / 1e3
        win = (x >= xt + 300.0) & (x <= xt + 1500.0)
        vals = []
        for lo, hi in BANDS:
            sel = win & (d >= lo) & (d < hi)
            vals.append(float(np.mean(vx[sel]) * 100.0) if sel.sum() > 20 else np.nan)
        tt.append(t); vp.append(vals[0]); vs.append(vals[1]); vd.append(vals[2])
        if int(round(t0)) % 5 == 0:
            print("%s  t=%5.1f  plate=%+6.3f  shallow=%+6.3f  deep=%+6.3f"
                  % (tag, t, vals[0], vals[1], vals[2]), flush=True)
    tt, vp, vs, vd = map(np.array, (tt, vp, vs, vd))
    dv = vp - vs
    res[tag] = dict(t=tt, vp=vp, vs=vs, vd=vd, dv=dv)
    with open(os.path.join(OUT, "decoupling_%s.csv" % tag), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["time_Myr", "vx_plate", "vx_shallow", "vx_deep", "dv"])
        w.writerows(zip(tt, vp, vs, vd, dv))
    print("wrote decoupling_%s.csv" % tag, flush=True)

# ---------------- figure ----------------
fig, axes = plt.subplots(1, 3, figsize=(15, 4.4), sharex=True, sharey=True,
                         layout="constrained")
for c, tag in enumerate(RUNS):
    a = res[tag]
    t, vp, vs, vd, dv = a["t"], a["vp"], a["vs"], a["vd"], a["dv"]

    ax = axes[c]
    ax.axhline(0, color="k", lw=0.7)
    # shade the interval where plate and shallow asthenosphere have opposite signs
    opp = (vp * vs < 0)
    if opp.any():
        ax.fill_between(t, -8, 8, where=opp, color="#e8c8c8", alpha=0.7, lw=0,
                        zorder=0, label="plate/asthenosphere opposite")
    ax.plot(t, vp, color=COLOR[tag], lw=2.0, label="plate (0-110 km)")
    ax.plot(t, vs, color=COLOR[tag], lw=1.4, ls="--", label="asthenosphere (110-260 km)")
    ax.plot(t, vd, color="#777777", lw=1.0, ls=":", label="deep (260-400 km)")
    ax.set_title(tag, fontsize=10)
    ax.set_ylim(-8, 8)
    ax.grid(alpha=0.3)
    ax.tick_params(labelsize=7)
    ax.set_xlabel("time (Myr)")
    if c == 0:
        ax.set_ylabel("mean horizontal velocity (cm yr$^{-1}$)\npositive = east")
        ax.legend(frameon=False, fontsize=6.5, loc="lower right")
    if c == 1:
        ax.legend(frameon=False, fontsize=6.5, loc="lower right")

fig.suptitle("Overriding-plate and asthenospheric velocities in the window 300-1500 km "
             "landward of the trench\nshaded = plate and shallow asthenosphere move in "
             "opposite directions (decoupled)", fontsize=10.5)
p = os.path.join(OUT, "t7_decoupling.png")
fig.savefig(p, dpi=180, facecolor="white")
plt.close(fig)
print("wrote", p)
