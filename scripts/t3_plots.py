import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

# ---- cluster paths (no fallbacks) ----------------------------------------
SCRATCH = {"crust1e19-full": "/mnt/home/3160334l/scratch/andes_FSp_final1",
           "crust1e20-full": "/mnt/home/3160334l/scratch/andes_FSp_final2",
           "crust1e19-m250": "/mnt/home/3160334l/scratch/andes_FSp_final3"}
T3DIR = os.path.expanduser("~/post_out/t3")
OUT   = os.path.expanduser("~/post_out/t3")
os.makedirs(OUT, exist_ok=True)

MODELS = ["crust1e19-full", "crust1e20-full", "crust1e19-m250"]
SERIES = {m: os.path.join(T3DIR, "series_%s.csv" % m) for m in MODELS}
STATS  = {m: os.path.join(SCRATCH[m], "statistics") for m in MODELS}

for _m in MODELS:
    for _p in (SERIES[_m], STATS[_m]):
        if not os.path.exists(_p):
            raise SystemExit("missing input file: " + _p)
print("inputs OK, writing to", OUT)

LABEL = {"crust1e19-full": "crust $10^{19}$ Pa s, weak to base",
         "crust1e20-full": "crust $10^{20}$ Pa s, weak to base",
         "crust1e19-m250": "crust $10^{19}$ Pa s, mantle below 250 km"}
COLOR = {"crust1e19-full": "C0", "crust1e20-full": "C3", "crust1e19-m250": "C2"}


def read_stats(path):
    t, vmax, vrms = [], [], []
    for line in open(path):
        if line.startswith("#"):
            continue
        p = line.split()
        if len(p) < 17:
            continue
        t.append(float(p[1]) / 1e6)
        vrms.append(float(p[15]))
        vmax.append(float(p[16]))
    return np.array(t), np.array(vmax), np.array(vrms)


def thin(t):
    """Keep every 0.1 Myr below 5 Myr, every 1 Myr above."""
    keep = np.zeros(t.size, bool)
    for i, x in enumerate(t):
        if x <= 5.0:
            keep[i] = True
        elif abs(x - round(x)) < 0.051:
            keep[i] = True
    return keep


def _medfilt(y, n=11):
    """NaN-safe running median (removes spikes, keeps steps)."""
    y = np.asarray(y, float)
    if len(y) < n:
        return y
    pad = n // 2
    yp = np.pad(y, pad, mode="edge")
    out = np.empty_like(y)
    for i in range(len(y)):
        out[i] = np.median(yp[i:i + n])
    return out


def _smooth(y, n=21):
    """NaN-safe running mean (edge padded)."""
    y = np.asarray(y, float)
    if len(y) < n:
        return y
    yp = np.pad(y, n // 2, mode="edge")
    return np.convolve(yp, np.ones(n) / n, mode="valid")


def _slope(t, x, win=4.0):
    """Local linear-fit slope of x(t) over +/- win/2 Myr; returns -dx/dt (retreat +)."""
    t = np.asarray(t, float); x = np.asarray(x, float)
    v = np.full(x.size, np.nan)
    for i in range(x.size):
        m = np.abs(t - t[i]) <= win / 2.0
        if m.sum() >= 5:
            v[i] = -np.polyfit(t[m], x[m], 1)[0]
    return v


ser = {}
for tag, path in SERIES.items():
    a = np.genfromtxt(path, delimiter=",", names=True)
    ser[tag] = a

sts = {tag: read_stats(p) for tag, p in STATS.items()}
os.makedirs(OUT, exist_ok=True)

# ---------- 1. RMS and maximum velocity ----------
fig, (a1, a2) = plt.subplots(2, 1, figsize=(8, 6), sharex=True, layout="constrained")
for tag, (t, vmax, vrms) in sts.items():
    k = thin(t)
    a1.plot(t[k], vmax[k], lw=1.2, color=COLOR[tag], label=LABEL[tag])
    a2.plot(t[k], vrms[k], lw=1.2, color=COLOR[tag], label=LABEL[tag])
a1.set_yscale("log"); a2.set_yscale("log")
a1.set_ylabel("max velocity (m/yr)")
a2.set_ylabel("RMS velocity (m/yr)")
a2.set_xlabel("time (Myr)")
a1.set_xlim(0, 60)
a1.legend(frameon=False, fontsize=8)
for ax in (a1, a2):
    ax.grid(alpha=0.3)
fig.suptitle("velocity from the statistics file", fontsize=12)
fig.savefig(os.path.join(OUT, "t3_velocity.png"), dpi=200, bbox_inches="tight")
plt.close(fig)

# ---------- 2. trench position and velocity ----------
fig, (a1, a2) = plt.subplots(2, 1, figsize=(8, 6), sharex=True, layout="constrained")
for tag, a in ser.items():
    t = a["time_Myr"]; k = thin(t)
    x = a["trench_x_km"]
    # 1.1 Myr median (kills single-frame detection hops) + 2.1 Myr mean
    xs = _smooth(_medfilt(x, 11), 21)
    a1.plot(t[k], x[k], lw=0.6, color=COLOR[tag], alpha=0.30)      # raw, thin
    a1.plot(t, xs, lw=1.3, color=COLOR[tag], label=LABEL[tag])     # smoothed
    v = _smooth(_slope(t, x, 4.0), 9)   # local 4 Myr linear fit, then 0.9 Myr mean
    a2.plot(t, v, lw=1.3, color=COLOR[tag])
a1.set_ylabel("trench position, x (km)")
a2.set_ylabel("trench velocity (mm/yr)\npositive = retreat")
a2.set_xlabel("time (Myr)")
a1.set_xlim(0, 60)
a2.axhline(0, color="k", lw=0.5)
for ax in (a1, a2):
    ax.grid(alpha=0.3)
a1.legend(frameon=False, fontsize=8)
fig.suptitle("trench = centroid of the deepest topography within 120 km seaward and 40 km landward of the plate boundary (C$_2$+C$_3$ = 0.5)\n"
             "thin line = raw position; thick line = 1.1 Myr median + 2.1 Myr mean; velocity = local linear fit over 4 Myr (+0.9 Myr mean)",
             fontsize=9)
fig.savefig(os.path.join(OUT, "t3_trench.png"), dpi=200, bbox_inches="tight")
plt.close(fig)

# ---------- 3. plate and convergence velocities ----------
fig, axes = plt.subplots(3, 1, figsize=(8, 8), sharex=True, layout="constrained")
for tag, a in ser.items():
    t = a["time_Myr"]; k = thin(t)
    axes[0].plot(t[k], a["v_sub_m_yr"][k] * 100, lw=1.2, color=COLOR[tag], label=LABEL[tag])
    axes[1].plot(t[k], a["v_ov_m_yr"][k] * 100, lw=1.2, color=COLOR[tag], label=LABEL[tag])
    axes[2].plot(t[k], a["v_conv_m_yr"][k] * 100, lw=1.2, color=COLOR[tag], label=LABEL[tag])
axes[0].set_ylabel("subducting plate (cm/yr)")
axes[1].set_ylabel("overriding plate (cm/yr)")
axes[2].set_ylabel("convergence (cm/yr)")
axes[2].set_xlabel("time (Myr)")
axes[0].set_xlim(0, 60)
axes[1].axhline(0, color="k", lw=0.5)
for ax in axes:
    ax.grid(alpha=0.3)
axes[0].legend(frameon=False, fontsize=8)
fig.suptitle("mean surface velocity, 500 km windows starting 300 km from the trench",
             fontsize=11)
fig.savefig(os.path.join(OUT, "t3_plates.png"), dpi=200, bbox_inches="tight")
plt.close(fig)

# ---------- 4. slab tip depth ----------
fig, ax = plt.subplots(figsize=(8, 4.5), layout="constrained")
for tag, a in ser.items():
    t = a["time_Myr"]; k = thin(t)
    tip = a["slab_tip_km"]
    hit = np.where(np.isfinite(tip) & (tip >= 660.0))[0]
    t660 = t[hit[0]] if hit.size else np.nan
    lab = LABEL[tag] + ("   - 660 km at %.1f Myr" % t660 if hit.size else "")
    ax.plot(t[k], tip[k], lw=1.4, color=COLOR[tag], label=lab)
    if hit.size:
        ax.plot(t660, tip[hit[0]], "o", color=COLOR[tag], ms=6)
ax.axhline(660, color="k", ls="--", lw=0.8)
ax.text(61, 660, "660 km", fontsize=8, va="center")
ax.set_xlim(0, 60)
ax.set_ylim(0, 950)
ax.set_xlabel("time (Myr)")
ax.set_ylabel("slab tip depth (km)")
ax.grid(alpha=0.3)
ax.legend(frameon=False, fontsize=8, loc="lower right")
fig.suptitle("slab tip = deepest point of the 1273 K isotherm below 100 km", fontsize=11)
fig.savefig(os.path.join(OUT, "t3_slabtip.png"), dpi=200, bbox_inches="tight")
plt.close(fig)

# ---------- 5. slab dip ----------
fig, (a1, a2) = plt.subplots(2, 1, figsize=(8, 6), sharex=True, layout="constrained")
for tag, a in ser.items():
    t = a["time_Myr"]; k = thin(t)
    a1.plot(t[k], a["dip_50_150_deg"][k], lw=1.2, color=COLOR[tag], label=LABEL[tag])
    a2.plot(t[k], a["dip_150_300_deg"][k], lw=1.2, color=COLOR[tag], label=LABEL[tag])
a1.set_ylabel("dip, 50-150 km (deg)")
a2.set_ylabel("dip, 150-300 km (deg)")
a2.set_xlabel("time (Myr)")
a1.set_xlim(0, 60)
a1.set_ylim(0, 90); a2.set_ylim(0, 90)
for ax in (a1, a2):
    ax.grid(alpha=0.3)
a1.legend(frameon=False, fontsize=8)
fig.suptitle("dip of the top of the slab (C$_1$ = 0.3 contour), from the horizontal", fontsize=11)
fig.savefig(os.path.join(OUT, "t3_dip.png"), dpi=200, bbox_inches="tight")
plt.close(fig)

# ---------- 6. flat-slab length ----------
fig, ax = plt.subplots(figsize=(8.6, 4.4), layout="constrained")
for tag, a in ser.items():
    t = a["time_Myr"]
    ax.step(t, a["flat_len_km"], where="post", lw=1.3,
            color=COLOR[tag], label=LABEL[tag])
ax.set_xlim(0, 60)
ax.set_ylim(0, 20)
ax.set_yticks([0, 5, 10, 15, 20])
ax.set_xlabel("time (Myr)")
ax.set_ylabel("flat-slab length (km)")
ax.grid(alpha=0.3)
ax.legend(frameon=False, fontsize=8, loc="upper left")
ax.text(0.98, 0.62,
        "quantised by the 5 km output grid: the value can only be 0, 5, 10, ...\n"
        "the longest flat run anywhere is 15 km, i.e. three grid cells",
        transform=ax.transAxes, ha="right", va="center", fontsize=7.5,
        color="0.25", bbox=dict(fc="white", ec="0.8", alpha=0.9, pad=3))
fig.suptitle("length of the slab top between 50 and 200 km depth whose local "
             "dip is below 15$^\\circ$", fontsize=10)
fig.savefig(os.path.join(OUT, "t3_flatslab.png"), dpi=200, bbox_inches="tight")
plt.close(fig)

print("wrote 6 figures to", OUT)

# ---------- summary numbers for the table ----------
print("\n%-8s %8s %8s %8s %8s %8s %8s %8s" %
      ("run", "t660", "tip60", "dip1_60", "dip2_60", "flat60", "conv5", "retreat"))
for tag, a in ser.items():
    t = a["time_Myr"]
    tip = a["slab_tip_km"]
    hit = np.where(np.isfinite(tip) & (tip >= 660.0))[0]
    t660 = t[hit[0]] if hit.size else np.nan
    k60 = int(np.argmin(np.abs(t - 60)))
    k5  = int(np.argmin(np.abs(t - 5)))
    retreat = a["trench_x_km"][0] - a["trench_x_km"][k60]
    print("%-8s %8.1f %8.0f %8.1f %8.1f %8.0f %8.3f %8.0f"
          % (tag, t660, tip[k60], a["dip_50_150_deg"][k60], a["dip_150_300_deg"][k60],
             a["flat_len_km"][k60], a["v_conv_m_yr"][k5], retreat))


