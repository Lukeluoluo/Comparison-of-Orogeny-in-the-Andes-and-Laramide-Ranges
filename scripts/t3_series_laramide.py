"""Post-processing series for the Laramide-type run (laramide_d3050).
Standalone: does not touch the three Andean runs.
Writes ~/post_out/t3_laramide/series_laramide_d3050.csv
"""
import os, re, csv, time
import argparse
import numpy as np
import pyvista as pv
from multiprocessing import Pool

YMAX = 2.0e6
COLD = 1273.15
C1_LEVEL = 0.3
PROCS = 6
XG = np.arange(0.0, 6000.0, 5.0)

RUNS = [("laramide_d3050", "/mnt/home/3160334l/scratch/laramide_d3050")]

OUT = os.path.expanduser("~/post_out/t3_laramide")


def frames_of(D):
    txt = open(os.path.join(D, "solution.pvd")).read()
    return [(float(t), f) for t, f in
            re.findall(r'timestep="([^"]+)"[^>]*?file="([^"]+)"', txt)]


def read_stats(D):
    steps, times = [], []
    for line in open(os.path.join(D, "statistics")):
        if line.startswith("#"):
            continue
        p = line.split()
        if len(p) < 17:
            continue
        steps.append(int(p[0]))
        times.append(float(p[1]) / 1e6)
    return np.array(steps), np.array(times)


def topo_profile(D, step):
    path = os.path.join(D, "dynamic_topography",
                        "dynamic_topography_top.%05d" % step)
    if not os.path.exists(path):
        return None
    a = np.loadtxt(path, comments="#", ndmin=2)
    x, eta = a[:, 0] / 1e3, a[:, 2]
    o = np.argsort(x, kind="mergesort")
    x, eta = x[o], eta[o]
    xu, inv, cnt = np.unique(x, return_inverse=True, return_counts=True)
    if cnt.max() > 1:
        s = np.zeros(xu.size)
        np.add.at(s, inv, eta)
        x, eta = xu, s / cnt
    return np.interp(XG, x, eta)


def plate_boundary(x, d, s):
    """Westernmost x where C_2 + C_3 = 0.5 at the surface."""
    sel = d < 20.0
    if sel.sum() < 10:
        return np.nan
    xx, ss = x[sel], s[sel]
    o = np.argsort(xx)
    xx, ss = xx[o], ss[o]
    above = ss >= 0.5
    if not above.any():
        return np.nan
    return float(xx[int(np.argmax(above))])


def continent_east(x, d, s):
    """Easternmost x where C_2 + C_3 = 0.5 at the surface."""
    sel = d < 20.0
    if sel.sum() < 10:
        return np.nan
    xx, ss = x[sel], s[sel]
    o = np.argsort(xx)
    xx, ss = xx[o], ss[o]
    above = ss >= 0.5
    if not above.any():
        return np.nan
    return float(xx[int(np.where(above)[0][-1])])


def surface_velocity(x, d, vx):
    sel = d < 20.0
    if sel.sum() < 20:
        return None
    xx, vv = x[sel], vx[sel]
    o = np.argsort(xx)
    xx, vv = xx[o], vv[o]
    xu, inv, cnt = np.unique(xx, return_inverse=True, return_counts=True)
    s = np.zeros(xu.size)
    np.add.at(s, inv, vv)
    return np.interp(XG, xu, s / cnt)


def slab_top_profile(x, d, msk):
    top = np.full(XG.size, np.nan)
    idx = np.digitize(x[msk], XG) - 1
    ok = (idx >= 0) & (idx < XG.size)
    for j, dd in zip(idx[ok], d[msk][ok]):
        if np.isnan(top[j]) or dd < top[j]:
            top[j] = dd
    return top


def fit_dip(x, d, lo, hi, min_pts=8, min_span=30.0):
    sel = (d >= lo) & (d < hi)
    if sel.sum() < min_pts:
        return np.nan
    xx, dd = x[sel], d[sel]
    if (dd.max() - dd.min()) < min_span:
        return np.nan
    edges = np.linspace(lo, hi, 11)
    cx, cd = [], []
    for i in range(10):
        s = (dd >= edges[i]) & (dd < edges[i + 1])
        if s.sum() >= 2:
            cx.append(xx[s].mean())
            cd.append(0.5 * (edges[i] + edges[i + 1]))
    if len(cx) < 3:
        return np.nan
    k, _ = np.polyfit(np.asarray(cd), np.asarray(cx), 1)
    return float(np.degrees(np.arctan2(1.0, abs(k))))


def geometry(job):
    """Everything that does not need the trench position."""
    D, rel, t_myr, step = job
    m = pv.read(os.path.join(D, rel))
    pts = m.points
    x = pts[:, 0] / 1e3
    d = (YMAX - pts[:, 1]) / 1e3
    c1 = np.asarray(m.point_data["C_1"], dtype=float)
    c2 = np.asarray(m.point_data["C_2"], dtype=float)
    c3 = np.asarray(m.point_data["C_3"], dtype=float)
    T  = np.asarray(m.point_data["T"], dtype=float)
    vx = np.asarray(m.point_data["velocity"], dtype=float)[:, 0]

    empty = dict(t=t_myr, edge=np.nan, ce=np.nan, tip=np.nan,
                 dip1=np.nan, dip2=np.nan, z=None, top=None, v=None)

    msk = c1 > C1_LEVEL
    if msk.sum() < 50:
        return empty

    cold = (T <= COLD) & (d > 100.0)
    tip = float(d[cold].max()) if cold.any() else np.nan

    z = topo_profile(D, step)
    if z is None:
        return empty
    zs = np.convolve(z, np.ones(5) / 5.0, mode="same")

    return dict(t=t_myr,
                edge=plate_boundary(x, d, c2 + c3),
                ce=continent_east(x, d, c2 + c3),
                tip=tip,
                dip1=fit_dip(x[msk], d[msk], 50.0, 150.0),
                dip2=(fit_dip(x[msk], d[msk], 150.0, 300.0)
                      if np.isfinite(tip) and tip >= 300.0 else np.nan),
                z=zs,
                top=slab_top_profile(x, d, msk),
                v=surface_velocity(x, d, vx))


def trench_series(rows, seaward=120.0, landward=40.0, band=400.0,
                  half_depth=30.0):
    """Trench position and depth from the topography at the plate boundary.

    The search band is [edge-120, edge+40], so the result always lies on the
    subducting side of the C_2+C_3 edge (apart from a 40 km tolerance for the
    grid resolution of the 0.5 contour).  Inside the band only points within
    `band` metres of the deepest one are used, and their weight is how far
    below that level they lie; the position is the weighted centroid of those
    points.  A centroid changes continuously as the profile evolves, so it
    cannot jump between the two lows near the trench the way "take the
    deepest point" does.  The depth is the lowest topography within
    +/-half_depth km of that position.
    """
    n = len(rows)
    tx = np.full(n, np.nan)
    td = np.full(n, np.nan)
    for i, r in enumerate(rows):
        z, e = r["z"], r["edge"]
        if z is None or not np.isfinite(e):
            continue
        m = (XG >= e - seaward) & (XG <= e + landward)
        if m.sum() < 3:
            continue
        zm = z[m]
        xm = XG[m]
        thr = zm.min() + band
        w = np.clip(thr - zm, 0.0, None)
        if w.sum() > 0.0:
            x0 = float((w * xm).sum() / w.sum())
        else:
            x0 = float(xm[int(np.argmin(zm))])
        tx[i] = x0
        m2 = np.abs(XG - x0) <= half_depth
        if m2.any():
            td[i] = float(z[m2].min())
    return tx, td


def flat_length(top, tx, dmin=50.0, dmax=200.0, dipmax=15.0, smooth=5):
    ok = np.isfinite(top)
    if ok.sum() < 20 or not np.isfinite(tx):
        return np.nan
    z = np.interp(XG, XG[ok], top[ok])
    zs = np.convolve(z, np.ones(smooth) / smooth, mode="same")
    dip = np.degrees(np.arctan(np.abs(np.gradient(zs, 5.0))))
    m = (XG >= tx) & ok & (zs >= dmin) & (zs < dmax) & (dip < dipmax)
    best = cur = 0
    for v in m:
        cur = cur + 1 if v else 0
        best = max(best, cur)
    return float(best * 5.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="all")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--procs", type=int, default=PROCS)
    args = ap.parse_args()

    os.makedirs(OUT, exist_ok=True)
    for tag, D in RUNS:
        if args.run not in ("all", tag):
            continue
        steps, times = read_stats(D)
        fr = frames_of(D)
        if args.limit:
            fr = fr[:args.limit]
        jobs = []
        for t, rel in fr:
            step = int(steps[int(np.argmin(np.abs(times - t / 1e6)))])
            jobs.append((D, rel, t / 1e6, step))
        print("%s: %d frames, %d processes" % (tag, len(jobs), args.procs), flush=True)

        t0 = time.time()
        rows = []
        with Pool(args.procs) as pool:
            for i, r in enumerate(pool.imap_unordered(geometry, jobs, chunksize=4)):
                rows.append(r)
                if (i + 1) % 100 == 0:
                    print("  geometry %d/%d  %.1f s"
                          % (i + 1, len(jobs), time.time() - t0), flush=True)
        rows.sort(key=lambda r: r["t"])

        tx, td = trench_series(rows)
        print("  trench located  (%.1f s)" % (time.time() - t0), flush=True)

        out = []
        for r, t, d_in in zip(rows, tx, td):
            v = r["v"]
            depth = d_in
            flat = flat_length(r["top"], t)
            vs = vo = conv = np.nan
            if v is not None and np.isfinite(t):
                a = (XG > t - 800.0) & (XG < t - 300.0)
                b = (XG > t + 300.0) & (XG < t + 800.0)
                if a.any() and b.any():
                    vs = float(v[a].mean())
                    vo = float(v[b].mean())
                    conv = vs - vo
            out.append((r["t"], t, depth, r["edge"], r["ce"], r["tip"],
                        r["dip1"], r["dip2"], flat, vs, vo, conv))

        path = os.path.join(OUT, "series_%s.csv" % tag)
        with open(path, "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["time_Myr", "trench_x_km", "trench_depth_m",
                        "plate_boundary_x_km", "continent_east_km",
                        "slab_tip_km",
                        "dip_50_150_deg", "dip_150_300_deg", "flat_len_km",
                        "v_sub_m_yr", "v_ov_m_yr", "v_conv_m_yr"])
            w.writerows(out)
        print("  wrote %s  (%.1f s)" % (path, time.time() - t0), flush=True)


if __name__ == "__main__":
    main()
