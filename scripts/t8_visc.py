"""Viscosity of the asthenosphere beneath the overriding plate (numbers only).

For each run and every 2 Myr: viscosity in the box 300-1500 km landward of the
trench and 110-260 km deep.  Prints mean / median / min and the fraction of
points below 1e19 Pa s.  No files are written.
"""
import os
import re
import csv
import numpy as np
import pyvista as pv

T3 = os.path.expanduser("~/post_out/t3")
RUNS = {
    "crust1e19-full": "/mnt/home/3160334l/scratch/andes_FSp_final1",
    "crust1e20-full": "/mnt/home/3160334l/scratch/andes_FSp_final2",
    "crust1e19-m250": "/mnt/home/3160334l/scratch/andes_FSp_final3",
}
TIMES = np.arange(0.0, 61.0, 2.0)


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


print("%-16s %6s %10s %10s %10s %10s %8s" %
      ("run", "t", "median", "mean", "min", "log10med", "frac<1e19"))
for tag, D in RUNS.items():
    te, xe = read_series(tag)
    fr = frames(os.path.join(D, "solution.pvd"))
    for t0 in TIMES:
        t, f = min(fr, key=lambda r: abs(r[0] - t0))
        xt = float(np.interp(t, te, xe))
        m = pv.read(os.path.join(D, f))
        eta = np.asarray(m.point_data["viscosity"])
        x = m.points[:, 0] / 1e3
        d = (2000e3 - m.points[:, 1]) / 1e3
        sel = (x >= xt + 300.0) & (x <= xt + 1500.0) & (d >= 110.0) & (d < 260.0)
        v = eta[sel]
        v = v[np.isfinite(v)]
        if v.size < 20:
            print("%-16s %6.1f  (too few points: %d)" % (tag, t, v.size), flush=True)
            continue
        med = float(np.median(v))
        print("%-16s %6.1f %10.2e %10.2e %10.2e %10.2f %8.3f" %
              (tag, t, med, float(v.mean()), float(v.min()),
               np.log10(med), float((v < 1e19).mean())), flush=True)
    print("", flush=True)
