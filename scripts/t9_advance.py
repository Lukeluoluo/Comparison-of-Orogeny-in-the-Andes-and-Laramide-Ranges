"""What changes at the trench reversal?  Print numbers and write a CSV.

For each run and selected times, in the overriding plate / asthenosphere:
  SR        median strain rate (s^-1) in 110-260 km
  tau_b     mean basal shear stress sigma_xz (Pa) at 100-125 km (sign matters)
  dSxx_OP   mean DEVIATORIC sigma_xx (Pa) in the overriding plate 0-110 km
  dSxx_ast  mean DEVIATORIC sigma_xx (Pa) in the asthenosphere 110-260 km
  sxx_OP    mean sigma_xx (Pa) in the overriding plate 0-110 km
  sxx_ast   mean sigma_xx (Pa) in the asthenosphere 110-260 km
  v_sh      mean vx (cm/yr) of the slab at 100-200 km  (prograde = east > 0)
  v_dp      mean vx of the slab at 400-600 km
  v_fix     mean vx (cm/yr) of the plate in a FIXED x window 3500-4000 km
            (a window that does not follow the trench -- checks the v_ov window)
  v_pile    mean vx (cm/yr) of the slab pile at 700-900 km  (pivot check)
  sp_pile   mean speed |v| (cm/yr) of the slab pile at 700-900 km

Field names are printed on the first frame; if the stress field is not found,
tau_b is computed as viscosity * du/dz.
"""
import os
import re
import csv
import numpy as np
import pyvista as pv

T3 = os.path.expanduser("~/post_out/t3")
OUT = os.path.expanduser("~/post_out/t9")
os.makedirs(OUT, exist_ok=True)
RUNS = {
    "crust1e19-full": "/mnt/home/3160334l/scratch/andes_FSp_final1",
    "crust1e20-full": "/mnt/home/3160334l/scratch/andes_FSp_final2",
    "crust1e19-m250": "/mnt/home/3160334l/scratch/andes_FSp_final3",
}
TIMES = [10.0, 20.0, 26.0, 30.0, 35.0, 40.0, 45.0, 50.0, 60.0]
PRINTED = [False]
ROWS = []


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


def get_stress(mesh):
    """Return (deviatoric sxx, sxz) arrays or (None, None).

    ASPECT writes stress as a 3x3 tensor in row-major order:
    [xx, xy, xz, yx, yy, yz, zx, zy, zz].  In this 2-D model x is horizontal
    and y is vertical, so the in-plane shear is sigma_xy and the deviatoric
    normal stress is (sigma_xx - sigma_yy)/2.
    """
    for key in ("stress", "stress_tensor"):
        if key in mesh.point_data:
            s = np.asarray(mesh.point_data[key])
            # 2-D model: x horizontal, y vertical.  The in-plane shear is
            # sigma_xy (index 1/3), the 2-D deviatoric sigma_xx is
            # (sigma_xx - sigma_yy)/2  (the out-of-plane component is zero).
            if s.ndim == 2 and s.shape[1] == 9:
                sxx, syy = s[:, 0], s[:, 4]
                sxy = 0.5 * (s[:, 1] + s[:, 3])
                return 0.5 * (sxx - syy), sxy
            if s.ndim == 2 and s.shape[1] >= 6:
                sxx, syy = s[:, 0], s[:, 1]
                return 0.5 * (sxx - syy), s[:, 3]
    return None, None


for tag, D in RUNS.items():
    te, xe = read_series(tag)
    fr = frames(os.path.join(D, "solution.pvd"))
    print("\n=== %s ===" % tag, flush=True)
    print("%6s %9s %10s %10s %10s %8s %8s %8s %8s %8s" %
          ("t", "SR", "tau_b(Pa)", "dSxx_OP", "dSxx_ast", "v_sh", "v_dp",
           "v_fix", "v_pile", "sp_pile"), flush=True)
    for t0 in TIMES:
        t, f = min(fr, key=lambda r: abs(r[0] - t0))
        xt = float(np.interp(t, te, xe))
        m = pv.read(os.path.join(D, f))
        if not PRINTED[0]:
            print("   fields: " + ", ".join(
                "%s%s" % (k, np.asarray(m.point_data[k]).shape) for k in sorted(m.point_data.keys())),
                flush=True)
            PRINTED[0] = True

        x = m.points[:, 0] / 1e3
        d = (2000e3 - m.points[:, 1]) / 1e3
        win = (x >= xt + 300.0) & (x <= xt + 1500.0)

        sr = None
        for key in ("strain rate", "strain_rate"):
            if key in m.point_data:
                sr = np.asarray(m.point_data[key])
                break
        if sr is not None and sr.ndim == 2:
            n = sr.shape[1]
            if n >= 6:      # xx, yy, zz, xy, xz, yz
                sr = np.sqrt(0.5 * (sr[:, 0] ** 2 + sr[:, 1] ** 2 + sr[:, 2] ** 2)
                             + sr[:, 3] ** 2 + sr[:, 4] ** 2 + sr[:, 5] ** 2)
            elif n == 3:    # 2D: xx, yy, xy
                sr = np.sqrt(0.5 * (sr[:, 0] ** 2 + sr[:, 1] ** 2) + sr[:, 2] ** 2)
            else:
                sr = sr[:, 0]
        sel = win & (d >= 110.0) & (d < 260.0)
        sr_med = float(np.median(sr[sel])) if sr is not None and sel.sum() > 20 else np.nan

        sxx, sxz = get_stress(m)
        # basal shear: mean sigma_xz at 100-125 km
        bas = win & (d >= 100.0) & (d < 125.0)
        tau_b = float(np.mean(sxz[bas])) if sxz is not None and bas.sum() > 20 else np.nan
        if np.isnan(tau_b):
            # fallback: viscosity * du/dz between 100 and 140 km
            eta = np.asarray(m.point_data["viscosity"], dtype=float)
            vx = np.asarray(m.point_data["velocity"])[:, 0]
            up, lo = d < 115.0, (d >= 115.0) & (d < 135.0)
            if (win & up).sum() > 20 and (win & lo).sum() > 20:
                tau_b = float(np.mean(eta[win & up]) *
                              (np.mean(vx[win & up]) - np.mean(vx[win & lo])) / 20e3)
        sxx_OP = float(np.mean(sxx[win & (d < 110.0)])) if sxx is not None else np.nan
        sxx_as = float(np.mean(sxx[sel])) if sxx is not None and sel.sum() > 20 else np.nan

        T = np.asarray(m.point_data["T"], dtype=float)
        vx = np.asarray(m.point_data["velocity"])[:, 0] * 100.0
        slab = (T < 1273.0) & (x > xt)
        sh = slab & (d >= 100.0) & (d < 200.0)
        dp = slab & (d >= 400.0) & (d < 600.0)
        v_sh = float(np.mean(vx[sh])) if sh.sum() > 20 else np.nan
        v_dp = float(np.mean(vx[dp])) if dp.sum() > 20 else np.nan
        fix = (x >= 3500.0) & (x <= 4000.0) & (d < 110.0)
        v_fix = float(np.mean(vx[fix])) if fix.sum() > 20 else np.nan
        vy = np.asarray(m.point_data["velocity"])[:, 1] * 100.0
        pile = slab & (d >= 700.0) & (d < 900.0)
        v_pile = float(np.mean(vx[pile])) if pile.sum() > 20 else np.nan
        sp_pile = (float(np.mean(np.hypot(vx[pile], vy[pile])))
                   if pile.sum() > 20 else np.nan)

        print("%6.0f %9.2e %10.2e %10.2e %10.2e %8.3f %8.3f %8.3f %8.3f %8.3f" %
              (t, sr_med, tau_b, sxx_OP, sxx_as, v_sh, v_dp, v_fix,
               v_pile, sp_pile), flush=True)
        ROWS.append(dict(run=tag, time=t, strain_rate=sr_med, tau_b=tau_b,
                         dSxx_OP=sxx_OP, dSxx_ast=sxx_as, v_sh=v_sh, v_dp=v_dp,
                         v_fix=v_fix, v_pile=v_pile, sp_pile=sp_pile))

cols = ["run", "time", "strain_rate", "tau_b", "dSxx_OP", "dSxx_ast",
        "v_sh", "v_dp", "v_fix", "v_pile", "sp_pile"]
csv_path = os.path.join(OUT, "advance.csv")
with open(csv_path, "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=cols)
    w.writeheader()
    w.writerows(ROWS)
print("\nwrote", csv_path)
