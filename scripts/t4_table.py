"""Build the task-4 summary table (one row per run)."""

import os
import numpy as np
import openpyxl
from openpyxl.styles import Font, Alignment, Border, Side, PatternFill
from openpyxl.utils import get_column_letter

BASE = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
OUT  = (os.path.expanduser("~/post_out/t3") if os.path.isdir(os.path.expanduser("~/post_out/t3"))
        else os.path.join(BASE, "part4-summary-table"))
MODELS = ["crust1e19-full", "crust1e20-full", "crust1e19-m250"]
T3DIR   = os.path.expanduser("~/post_out/t3")
T2DIR   = os.path.expanduser("~/post_out/t2")
SCRATCH = {"crust1e19-full": "/mnt/home/3160334l/scratch/andes_FSp_final1",
           "crust1e20-full": "/mnt/home/3160334l/scratch/andes_FSp_final2",
           "crust1e19-m250": "/mnt/home/3160334l/scratch/andes_FSp_final3"}
STATS   = {m: os.path.join(SCRATCH[m], "statistics") for m in MODELS}


def _first(*paths):
    for q in paths:
        if q and os.path.exists(q):
            return q
    return None


def _slope(t, x, win=4.0):
    """Local linear-fit slope of x(t) over +/- win/2 Myr; returns -dx/dt (retreat +)."""
    t = np.asarray(t, float); x = np.asarray(x, float)
    v = np.full(x.size, np.nan)
    for i in range(x.size):
        m = np.abs(t - t[i]) <= win / 2.0
        if m.sum() >= 5:
            v[i] = -np.polyfit(t[m], x[m], 1)[0]
    return v

TIMES = [5.0, 10.0, 20.0, 40.0, 60.0]          # 2.5 Myr dropped: still inside the spin-up
RUNS  = [("crust1e19-full", "1e19, weak to base", 128, "1-16:53:19"),
         ("crust1e20-full", "1e20, weak to base", 128, "1-00:55:30"),
         ("crust1e19-m250", "1e19, mantle below 250 km", 128, "1-15:45:50")]


def hours(elapsed):
    d, hms = elapsed.split("-") if "-" in elapsed else ("0", elapsed)
    h, m, s = [int(x) for x in hms.split(":")]
    return int(d) * 24 + h + m / 60.0 + s / 3600.0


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


def at(t, y, t0):
    k = int(np.argmin(np.abs(t - t0)))
    return float(y[k]) if np.isfinite(y[k]) else np.nan


QUANT = [
    ("trench depth (km)",                 "series", "trench_depth_km"),
    ("mean OP elevation (m)",             "topo",   "mean_elev_OP_m"),
    ("max velocity (cm/yr)",              "stats",  "vmax"),
    ("RMS velocity (cm/yr)",              "stats",  "vrms"),
    ("trench position (km)",              "series", "trench_x_km"),
    ("trench velocity (mm/yr)",           "series", "v_trench"),
    ("subducting plate velocity (cm/yr)", "series", "v_sub"),
    ("overriding plate velocity (cm/yr)", "series", "v_ov"),
    ("convergence velocity (cm/yr)",      "series", "v_conv"),
    ("slab tip depth (km)",               "series", "slab_tip_km"),
    ("slab dip 50-150 km (deg)",          "series", "dip_50_150_deg"),
    ("slab dip 150-300 km (deg)",         "series", "dip_150_300_deg"),
    ("flat-slab length (km)",             "series", "flat_len_km"),
]

rows = {}
info = {}
for tag, visc, cores, elapsed in RUNS:
    sp = _first(os.path.join(T3DIR, "series_%s.csv" % tag),
                os.path.join(BASE, tag, "series_%s.csv" % tag))
    tpp = _first(os.path.join(T2DIR, "topo_timeseries_%s.csv" % tag),
                 os.path.join(T3DIR, "topo_timeseries_%s.csv" % tag),
                 os.path.join(BASE, "part2-topography", "topo_timeseries_%s.csv" % tag),
                 os.path.join(BASE, tag, "topo_timeseries_%s.csv" % tag))
    stp = _first(STATS[tag], os.path.join(BASE, tag, "statistics"))
    for _p in (sp, tpp, stp):
        if _p is None:
            raise SystemExit("missing input for %s (series/topo/statistics)" % tag)
    s = np.genfromtxt(sp, delimiter=",", names=True)
    t = s["time_Myr"]
    tp = np.genfromtxt(tpp, delimiter=",", names=True)
    ts, vmax, vrms = read_stats(stp)

    # same estimator as t3_plots.py: local 4 Myr linear fit, then 0.9 Myr mean
    v_tr = _slope(t, s["trench_x_km"], 4.0)
    v_tr = np.convolve(np.pad(v_tr, 4, mode="edge"), np.ones(9) / 9.0, mode="valid")

    rec = {}
    for label, src, key in QUANT:
        vals = []
        for t0 in TIMES:
            if src == "series":
                if key == "trench_depth_km":
                    vals.append(at(tp["time_Myr"], tp["trench_depth_m"] / 1e3, t0))
                elif key == "v_trench":
                    vals.append(at(t, v_tr, t0))
                elif key == "v_sub":
                    vals.append(at(t, s["v_sub_m_yr"] * 100.0, t0))
                elif key == "v_ov":
                    vals.append(at(t, s["v_ov_m_yr"] * 100.0, t0))
                elif key == "v_conv":
                    vals.append(at(t, s["v_conv_m_yr"] * 100.0, t0))
                else:
                    vals.append(at(t, s[key], t0))
            elif src == "topo":
                vals.append(at(tp["time_Myr"], tp[key], t0))
            else:
                vals.append(at(ts, (vmax * 100.0) if key == "vmax" else (vrms * 100.0), t0))
        rec[label] = vals
    rows[tag] = rec

    tip = s["slab_tip_km"]
    hit = np.where(np.isfinite(tip) & (tip >= 660.0))[0]
    h = hours(elapsed)
    info[tag] = dict(visc=visc, cores=cores, elapsed=elapsed, hours=h,
                     flatmax=float(np.nanmax(s["flat_len_km"])),
                     core_hours=cores * h,
                     t660=(float(t[hit[0]]) if hit.size else np.nan),
                     t_end=float(t[-1]))

wb = openpyxl.Workbook()
ws = wb.active
ws.title = "Table"

bold = Font(bold=True)
thin = Side(style="thin", color="999999")
box = Border(left=thin, right=thin, top=thin, bottom=thin)
grp_fill = PatternFill("solid", fgColor="DDE6F0")

col = 1
ws.cell(row=1, column=col, value="run").font = bold
ws.cell(row=1, column=col + 1, value="C$_1$ viscosity (Pa s)".replace("$_1$", "1")).font = bold
ws.cell(row=2, column=col, value="")
col += 2

for label, _, _ in QUANT:
    ws.cell(row=1, column=col, value=label).font = bold
    ws.merge_cells(start_row=1, start_column=col, end_row=1, end_column=col + len(TIMES) - 1)
    ws.cell(row=1, column=col).alignment = Alignment(horizontal="center")
    ws.cell(row=1, column=col).fill = grp_fill
    for j, t0 in enumerate(TIMES):
        c = ws.cell(row=2, column=col + j, value="%g Myr" % t0)
        c.font = bold
        c.alignment = Alignment(horizontal="center")
        c.fill = grp_fill
    col += len(TIMES)

info_col = col
ws.cell(row=1, column=info_col, value="wall clock").font = bold
ws.cell(row=1, column=info_col + 1, value="cores").font = bold
ws.cell(row=1, column=info_col + 2, value="core-hours").font = bold
ws.cell(row=1, column=info_col + 3, value="reaches 660 km (Myr)").font = bold
ws.cell(row=1, column=info_col + 4, value="max flat-slab length, whole run (km)").font = bold
ws.cell(row=1, column=info_col + 4).alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
ws.cell(row=2, column=info_col, value="")
ws.cell(row=2, column=info_col + 1, value="")
ws.cell(row=2, column=info_col + 2, value="")
ws.cell(row=2, column=info_col + 3, value="")
ws.cell(row=2, column=info_col + 4, value="")

for i, (tag, _, _, _) in enumerate(RUNS):
    r = 3 + i
    ws.cell(row=r, column=1, value=tag).font = bold
    ws.cell(row=r, column=2, value=info[tag]["visc"])
    c = 3
    for label, _, _ in QUANT:
        for v in rows[tag][label]:
            cell = ws.cell(row=r, column=c, value=(None if not np.isfinite(v) else round(v, 2)))
            cell.number_format = "0.00"
            c += 1
    ws.cell(row=r, column=info_col, value=info[tag]["elapsed"])
    ws.cell(row=r, column=info_col + 1, value=info[tag]["cores"])
    ws.cell(row=r, column=info_col + 2, value=round(info[tag]["core_hours"])).number_format = "#,##0"
    ws.cell(row=r, column=info_col + 3,
            value=(round(info[tag]["t660"], 1) if np.isfinite(info[tag]["t660"]) else None))
    ws.cell(row=r, column=info_col + 4, value=round(info[tag]["flatmax"], 0))

for r in ws.iter_rows(min_row=1, max_row=2 + len(RUNS), max_col=info_col + 4):
    for cell in r:
        cell.border = box
        if cell.column >= info_col:
            cell.alignment = Alignment(horizontal="center")

ws.freeze_panes = "C3"
ws.column_dimensions["A"].width = 20
ws.column_dimensions["B"].width = 26
for j in range(3, info_col + 4):
    ws.column_dimensions[get_column_letter(j)].width = 9
for j in range(info_col, info_col + 5):
    ws.column_dimensions[get_column_letter(j)].width = 13
for j in range(1, info_col + 5):
    ws.cell(row=1, column=j).alignment = Alignment(horizontal="center",
                                                   vertical="center", wrap_text=True)
ws.row_dimensions[1].height = 42
ws.row_dimensions[2].height = 18
ws.cell(row=1, column=1).alignment = Alignment(vertical="center")

# ---------- tidy sheet ----------
ws2 = wb.create_sheet("tidy")
ws2.append(["run", "C1 viscosity", "time (Myr)", "quantity", "value", "unit"])
for tag, visc, _, _ in RUNS:
    for label, _, _ in QUANT:
        for t0, v in zip(TIMES, rows[tag][label]):
            ws2.append([tag, visc, t0, label,
                        None if not np.isfinite(v) else round(float(v), 3), ""])
for j, w in enumerate([20, 26, 11, 32, 10, 6], start=1):
    ws2.column_dimensions[get_column_letter(j)].width = w
ws2.freeze_panes = "A2"

# ---------- run info sheet ----------
ws3 = wb.create_sheet("runs")
ws3.append(["run", "C1 viscosity (Pa s)", "cores", "wall clock", "hours",
            "core-hours", "end time (Myr)", "core-hours per Myr"])
for tag, _, _, _ in RUNS:
    i = info[tag]
    ws3.append([tag, i["visc"], i["cores"], i["elapsed"], round(i["hours"], 2),
                round(i["core_hours"]), i["t_end"],
                round(i["core_hours"] / i["t_end"])])
for j, w in enumerate([20, 26, 8, 13, 8, 12, 14, 18], start=1):
    ws3.column_dimensions[get_column_letter(j)].width = w

os.makedirs(OUT, exist_ok=True)
path = os.path.join(OUT, "task4_summary_table.xlsx")
wb.save(path)
print("wrote", path)

# console summary
print("\n%-8s %9s %9s %9s %9s %9s" % ("run", "hours", "core-h", "t660", "tip60", "flat-max"))
for tag, _, _, _ in RUNS:
    i = info[tag]
    print("%-8s %9.1f %9.0f %9.1f %9.1f %9.1f"
          % (tag, i["hours"], i["core_hours"], i["t660"],
             rows[tag]["slab tip depth (km)"][-1], info[tag]["flatmax"]))

