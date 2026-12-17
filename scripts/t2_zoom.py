"""Zoom on the trench region for the two 1e19 runs, every 2 Myr from 20 to 40 Myr.

Ordered like Figure D of t2_topo.py:
  red solid   = trench position at this time
  grey dashed = trench position 2 Myr earlier
Output: ~/post_out/t2/1e19_zoom.png
"""
import os
import re
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = os.path.expanduser("~/post_out/t2")
T3 = os.path.expanduser("~/post_out/t3")
os.makedirs(OUT, exist_ok=True)

RUNS = [("crust1e19-full", "/mnt/home/3160334l/scratch/andes_FSp_final1"),
        ("crust1e19-m250", "/mnt/home/3160334l/scratch/andes_FSp_final3")]

TIMES = list(range(20, 41, 2))   # 20, 22, ..., 40 Myr
HALF = 150.0                     # +/- km around the trench (300 km window)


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
    p = os.path.join(T3, "series_%s.csv" % tag)
    a = np.genfromtxt(p, delimiter=",", names=True)
    return a["time_Myr"], a["trench_x_km"]


data = {}
for tag, D in RUNS:
    steps, times = read_stats(os.path.join(D, "statistics"))
    files = topo_files(D)
    te, xtr = read_series(tag)
    tfs = [(float(np.interp(step, steps, times)), path) for step, path in files]

    prof = {}
    for tgt in TIMES:
        cand = [(abs(t - tgt), t, p) for t, p in tfs if abs(t - tgt) < 0.05]
        if not cand:
            continue
        dt, t_myr, p = min(cand)
        prof[tgt] = (t_myr, load_prof(p))
        print("%s  t=%.3f Myr  loaded" % (tag, t_myr))
    data[tag] = dict(te=te, xtr=xtr, prof=prof)
    print("%s: %d / %d times found" % (tag, len(prof), len(TIMES)))

ncol = len(TIMES)
fig, axes = plt.subplots(len(RUNS), ncol, figsize=(2.35 * ncol, 5.2),
                         sharey=True, layout="constrained")

for r, (tag, D) in enumerate(RUNS):
    te, xtr, prof = data[tag]["te"], data[tag]["xtr"], data[tag]["prof"]
    for c, tgt in enumerate(TIMES):
        ax = axes[r, c]
        if tgt not in prof:
            ax.axis("off")
            continue
        t_myr, (x, eta) = prof[tgt]
        xt = float(np.interp(t_myr, te, xtr))
        m = np.abs(x - xt) <= HALF
        ax.plot(x[m], eta[m], lw=1.4, color="#1f3b73", zorder=3)
        ax.axvline(xt, color="#e01b24", lw=2.0, zorder=4)
        xp = float(np.interp(tgt - 2.0, te, xtr))
        ax.axvline(xp, color="#6b6b6b", lw=1.1, ls="--", zorder=2)
        ax.set_xlim(xt - HALF, xt + HALF)
        ax.axhline(0.0, color="k", lw=0.3, alpha=0.5)
        ax.grid(alpha=0.3)
        ax.tick_params(labelsize=6)
        ax.text(0.98, 0.04, "%d Myr" % tgt, transform=ax.transAxes,
                ha="right", fontsize=7)
        if c == 0:
            ax.set_ylabel("%s\ntopography (m)" % tag, fontsize=7)
        if r == len(RUNS) - 1:
            ax.set_xlabel("x (km)", fontsize=7)

fig.suptitle("trench region (+/-150 km, 300 km window), 20-40 Myr, 2 Myr steps: "
             "red = trench at this time; grey dashed = trench at the previous Myr",
             fontsize=10)
p = os.path.join(OUT, "1e19_zoom.png")
fig.savefig(p, dpi=180, bbox_inches="tight")
plt.close(fig)
print("wrote", p)

