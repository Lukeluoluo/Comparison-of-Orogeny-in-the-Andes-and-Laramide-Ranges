"""Density / buoyancy diagnostics for the three Andean runs (v2, fixed masks).

slab    := T < 1273 K, landward of the trench, and deeper than 120 km.
           The continental lithosphere is 110 km thick, so nothing above the
           slab can contaminate the sample below 120 km.
rho_ref := median density, at the same depth, of ambient mantle points (T > 1400 K).
Pi      := integral of (rho_slab - rho_ref) dz over the slab  [kg m^-2].
h_req   := Pi / |dRho_crust|  ->  the crust thickness that would be needed to
           offset the slab's excess buoyancy (compare with the 7.5 km we have).

Outputs in ~/post_out/density: buoyancy_<tag>.csv, buoyancy_profile_<tag>.csv,
buoyancy_summary.csv, fig_buoyancy.png
"""
import os
import re
import csv
import numpy as np
import pyvista as pv
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

T3DIR = os.path.expanduser("~/post_out/t3")
OUT = os.path.expanduser("~/post_out/density")
os.makedirs(OUT, exist_ok=True)

RUNS = {
    "crust1e19-full": "/mnt/home/3160334l/scratch/andes_FSp_final1",
    "crust1e20-full": "/mnt/home/3160334l/scratch/andes_FSp_final2",
    "crust1e19-m250": "/mnt/home/3160334l/scratch/andes_FSp_final3",
}
COLOR = {"crust1e19-full": "#1f6fb4", "crust1e20-full": "#c0392b",
         "crust1e19-m250": "#2e8b57"}

TIMES = [5.0, 10.0, 20.0, 40.0, 60.0]
BANDS = [(120.0, 660.0), (660.0, 1000.0)]
DEPTHS = np.arange(125.0, 1000.0, 25.0)
DRHO_CRUST = 125.0        # rho0 contrast 3300 - 3175
GET_RHO_DONE = [False]


def read_series(path):
    t, x = [], []
    with open(path) as fh:
        for row in csv.DictReader(fh):
            t.append(float(row["time_Myr"]))
            x.append(float(row["trench_x_km"]))
    return np.array(t), np.array(x)


def frames(pvd_path):
    txt = open(pvd_path, encoding="utf-8", errors="ignore").read()
    pairs = re.findall(r'timestep="([^"]+)"[^>]*?file="([^"]+)"', txt)
    return [(float(a) / 1e6, b) for a, b in pairs]


def write_csv(path, rows, fields):
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in fields})


def analyse(mesh, xt_km):
    T = np.asarray(mesh.point_data["T"], dtype=float)
    c1 = np.asarray(mesh.point_data["C_1"], dtype=float)
    if "density" in mesh.point_data:
        rho = np.asarray(mesh.point_data["density"], dtype=float)
    else:                                   # rebuild rho = rho0(T) from composition
        rho0 = np.full_like(T, 3300.0)
        for cn, r0 in (("C_1", 3175.0), ("C_2", 3150.0), ("C_3", 3150.0)):
            if cn in mesh.point_data:
                rho0 = rho0 + np.asarray(mesh.point_data[cn], dtype=float) * (r0 - 3300.0)
        rho = rho0 * (1.0 - 3.0e-5 * (T - 1573.0))
        if not GET_RHO_DONE[0]:
            print("    (no 'density' array: rebuilt from T and C)", flush=True)
            GET_RHO_DONE[0] = True
    x = mesh.points[:, 0] / 1e3
    d = (2000e3 - mesh.points[:, 1]) / 1e3

    # slab: cold, landward of the trench, and below the 110 km continental root
    slab = (T < 1273.0) & (x > xt_km) & (d > 120.0)
    amb = T > 1400.0

    prof = []
    for z in DEPTHS:
        band = np.abs(d - z) < 12.5
        s, a = band & slab, band & amb
        if a.sum() < 20:
            continue
        ref = float(np.median(rho[a]))
        if s.sum() < 20:
            prof.append(dict(depth=float(z), rho_slab=np.nan, rho_ref=ref, dRho=np.nan))
        else:
            m = float(rho[s].mean())
            prof.append(dict(depth=float(z), rho_slab=m, rho_ref=ref, dRho=m - ref))

    rows = []
    for lo, hi in BANDS:
        band = (d >= lo) & (d < hi)
        s, a = band & slab, band & amb
        rec = dict(d_lo=lo, d_hi=hi, n=int(s.sum()), rho_ref=np.nan, rho_mean=np.nan,
                   rho_min=np.nan, rho_max=np.nan, dRho_mean=np.nan,
                   dRho_min=np.nan, dRho_max=np.nan, Pi=np.nan)
        if s.sum() > 20 and a.sum() > 20:
            ref = float(np.median(rho[a]))
            pm = [p for p in prof if lo <= p["depth"] < hi and np.isfinite(p["dRho"])]
            rec.update(n=int(s.sum()), rho_ref=ref, rho_mean=float(rho[s].mean()),
                       rho_min=float(rho[s].min()), rho_max=float(rho[s].max()),
                       dRho_mean=float(rho[s].mean() - ref),
                       dRho_min=float(rho[s].min() - ref),
                       dRho_max=float(rho[s].max() - ref),
                       Pi=float(np.nansum([p["dRho"] for p in pm]) * 25.0e3)
                       if pm else np.nan)
        rows.append(rec)
    return rows, prof


summary, allprof = [], {}
print("%-16s %6s %8s %8s %9s %9s %10s %8s" %
      ("run", "t", "rho_mean", "dRho_min", "dRho_max", "Pi_total", "h_req(km)", "frac"),
      flush=True)

for tag, d_ in RUNS.items():
    ts, xs = read_series(os.path.join(T3DIR, "series_%s.csv" % tag))
    fr = frames(os.path.join(d_, "solution.pvd"))
    per_run, prof_run = [], []
    for t0 in TIMES:
        t, f = min(fr, key=lambda r: abs(r[0] - t0))
        xt = float(np.interp(t, ts, xs))
        print("  reading %s  t=%.1f Myr ..." % (tag, t), flush=True)
        rows, prof = analyse(pv.read(os.path.join(d_, f)), xt)
        for r in rows:
            r["time"] = t
            per_run.append(r)
        for p in prof:
            p["time"] = t
            prof_run.append(p)
        valid = [r for r in rows if np.isfinite(r["Pi"])]
        tot = float(np.nansum([r["Pi"] for r in valid])) if valid else np.nan
        h_req = tot / DRHO_CRUST / 1e3 if np.isfinite(tot) else np.nan   # km
        summary.append(dict(run=tag, time=t, Pi_total=tot, h_req_km=h_req,
                            frac=(7.5 / h_req if np.isfinite(h_req) and h_req > 0 else np.nan)))
        print("%-16s %6.1f %8.1f %8.1f %8.1f %9.2e %10.1f %8.3f"
              % (tag, t,
                 np.nanmean([r["rho_mean"] for r in valid]) if valid else np.nan,
                 min(r["dRho_min"] for r in valid) if valid else np.nan,
                 max(r["dRho_max"] for r in valid) if valid else np.nan,
                 tot, h_req, 7.5 / h_req if h_req and h_req > 0 else np.nan), flush=True)
    write_csv(os.path.join(OUT, "buoyancy_%s.csv" % tag), per_run,
              ["time", "d_lo", "d_hi", "n", "rho_ref", "rho_mean", "rho_min", "rho_max",
               "dRho_mean", "dRho_min", "dRho_max", "Pi"])
    write_csv(os.path.join(OUT, "buoyancy_profile_%s.csv" % tag), prof_run,
              ["time", "depth", "rho_slab", "rho_ref", "dRho"])
    allprof[tag] = prof_run

write_csv(os.path.join(OUT, "buoyancy_summary.csv"), summary,
          ["run", "time", "Pi_total", "h_req_km", "frac"])

# ---------------- figure ----------------
fig, (a1, a2, a3) = plt.subplots(1, 3, figsize=(15, 4.4), layout="constrained")

for tag, pr in allprof.items():
    z = [p["depth"] for p in pr if abs(p["time"] - 20.0) < 0.05 and np.isfinite(p["dRho"])]
    v = [p["dRho"] for p in pr if abs(p["time"] - 20.0) < 0.05 and np.isfinite(p["dRho"])]
    if z:
        a1.plot(v, z, color=COLOR[tag], lw=1.5, label=tag)
a1.axvline(0, color="k", lw=0.7)
a1.set_xlim(0, None)
a1.invert_yaxis()
a1.set_xlabel(r"$\rho_{\rm slab}-\rho_{\rm ref}$  (kg m$^{-3}$)")
a1.set_ylabel("depth (km)")
a1.set_title("(a) slab excess density at 20 Myr", fontsize=9)
a1.legend(frameon=False, fontsize=7)
a1.grid(alpha=0.3)

for tag in RUNS:
    tt = [s["time"] for s in summary if s["run"] == tag]
    pp = [s["Pi_total"] / 1e6 for s in summary if s["run"] == tag]
    a2.plot(tt, pp, "o-", color=COLOR[tag], lw=1.5, ms=3, label=tag)
a2.axhline(0, color="k", lw=0.7)
a2.set_xlabel("time (Myr)")
a2.set_ylabel(r"$\Pi$  ($10^6$ kg m$^{-2}$)")
a2.set_title("(b) integrated slab excess", fontsize=9)
a2.legend(frameon=False, fontsize=6.5)
a2.grid(alpha=0.3)

tags = list(RUNS)
h20 = [next((s["h_req_km"] for s in summary if s["run"] == k and abs(s["time"] - 20) < .05), np.nan)
       for k in tags]
a3.bar(np.arange(len(tags)), h20, width=0.55, color="#555555", label="crust needed")
a3.axhline(7.5, color="#4c9be8", lw=1.6, ls="--", label="crust in the model (7.5 km)")
a3.axhline(20.0, color="#c0392b", lw=1.6, ls=":", label="Laramide test (20 km)")
a3.set_xticks(np.arange(len(tags)))
a3.set_xticklabels([k.replace("crust", "").replace("-full", "") for k in tags], fontsize=7)
a3.set_ylabel("equivalent crust thickness (km)")
a3.set_title("(c) crust needed to offset the slab at 20 Myr", fontsize=9)
a3.legend(frameon=False, fontsize=6.5)
a3.grid(alpha=0.3, axis="y")

fig.suptitle("Density and buoyancy of the subducting slab", fontsize=11)
fig.savefig(os.path.join(OUT, "fig_buoyancy.png"), dpi=200, facecolor="white")
print("\nwrote", OUT, flush=True)

