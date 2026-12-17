# Post-processing scripts

Six scripts, four of which read the ASPECT output and two of which work from
the small CSV files they produce.

## Requirements

`python3` with `numpy`, `matplotlib` and `pyvista` for the four that read the
output, and `openpyxl` for the table. No other packages are used.

## Input: the ASPECT output

Each run directory must contain

```
solution.pvd                      list of frames (601 frames, one per 0.1 Myr)
solution/solution-NNNNN.pvtu      the frames themselves
dynamic_topography/               dynamic_topography_top.NNNNN, one per timestep
statistics                        one row per timestep, 21 columns
```

The scripts expect three run directories, set in the `RUNS` list at the top of
each file:

| tag | directory |
|---|---|
| `crust1e19-full` | `/mnt/home/3160334l/scratch/andes_FSp_final1` |
| `crust1e20-full` | `/mnt/home/3160334l/scratch/andes_FSp_final2` |
| `crust1e19-m250` | `/mnt/home/3160334l/scratch/andes_FSp_final3` |

## The six scripts

### Read the ASPECT output (run on the cluster)

**`t1_slab.py`** — for each run, loads the frames nearest 0, 1, 2, 3, 4, 5, 10,
20, 40 and 60 Myr and makes one figure per run with two panels per time: the
full domain with a red box marking the zoom window, and below it the window
(x = 1500–4500 km, depth 0–1100 km) at true scale, coloured by viscosity on a
log scale of 1e18–1e24, with the C₁ = 0.3 contour drawn on top.
Writes `~/post_out/t1/<tag>_slab.png`. Takes about 15 minutes for all three runs.

**`t1_t0.py`** — loads the first frame of crust1e19-full and plots temperature, C₁, C₂
and C₃ in the zoom window.
Writes `~/post_out/t1/t0_T_composition.png`. Takes a few seconds.

**`t3_series.py`** — reads every frame and the matching topography file and
writes one CSV row per frame. This is the only script that produces the
measurements used in parts 3 and 4.
Writes `~/post_out/t3/series_<tag>.csv`.
Takes about one minute per run with `--procs 8`. Options: `--run <tag>` for a
single run, `--limit <n>` for the first n frames only, `--procs <n>`.

**`t2_topo.py`** — reads every topography file, and the CSV written by
`t3_series.py` for the plate boundary, the trench position and the eastern edge
of the continent.
Writes `~/post_out/t2/topo_timeseries_<tag>.csv`, `topo_profiles.png`,
`topo_spacetime.png` and `topo_timeseries.png`.
It must be run after `t3_series.py`. Takes about three minutes.

### Work from the CSV files (run anywhere)

**`t3_plots.py`** — reads `series_<tag>.csv` and `statistics` for each run and
writes the six figures of part 3: `t3_velocity.png`, `t3_trench.png`,
`t3_plates.png`, `t3_slabtip.png`, `t3_dip.png`, `t3_flatslab.png`.

**`t4_table.py`** — reads `series_<tag>.csv`, `topo_timeseries_<tag>.csv` and
`statistics` and writes `task4_summary_table.xlsx`, with three sheets: `Table`
(the summary table), `tidy` (the same values one per row) and `runs` (the run
names and machine time).

Both scripts locate their input from their own position: `BASE` is the parent
directory of the folder that holds the scripts, and the three run folders are
expected inside `BASE`.

## Order to run

```
python3 -u t1_slab.py               (independent)
python3 -u t1_t0.py                 (independent)
python3 -u t3_series.py --procs 8
python3 -u t2_topo.py               (needs the output of t3_series.py)
```

Then copy the results into the folder layout that the two plotting scripts
expect and run them:

```
<tag>/series_<tag>.csv              from  ~/post_out/t3/
<tag>/topo_timeseries_<tag>.csv     from  ~/post_out/t2/
<tag>/statistics                    from  the ASPECT run directory
<tag>/<tag>_slab.png                from  ~/post_out/t1/
part1-slab-views/t0_T_composition.png   from  ~/post_out/t1/
part2-topography/*.png              from  ~/post_out/t2/

python3 t3_plots.py
python3 t4_table.py
```

## `series_<tag>.csv`

One row per frame (601 rows), 12 columns:

| column | meaning |
|---|---|
| `time_Myr` | model time |
| `trench_x_km` | weighted centroid of the deepest topography in the band from 120 km seaward to 40 km landward of the plate boundary |
| `trench_depth_m` | lowest smoothed topography within 30 km of that position |
| `plate_boundary_x_km` | westernmost point where C₂ + C₃ = 0.5 at the surface |
| `continent_east_km` | easternmost point where C₂ + C₃ = 0.5 at the surface |
| `slab_tip_km` | deepest point of the 1273 K isotherm below 100 km |
| `dip_50_150_deg` | dip of the top of the slab, straight-line fit over 50–150 km depth |
| `dip_150_300_deg` | the same over 150–300 km, reported only once the slab tip passes 300 km |
| `flat_len_km` | longest run with the top of the slab between 50 and 200 km depth and a local dip below 15° |
| `v_sub_m_yr` | mean surface velocity 300–800 km seaward of the trench |
| `v_ov_m_yr` | mean surface velocity 300–800 km landward of the trench |
| `v_conv_m_yr` | the difference of the two |

## `topo_timeseries_<tag>.csv`

One row per timestep (30 000–32 000 rows), 5 columns: `time_Myr`,
`trench_depth_m`, `trench_x_km`, `mean_elev_OP_m` (mean elevation 300–1800 km
landward of the trench) and `continent_east_km`.

## Conventions

* Depth is measured downwards from the top of the box (y = 2000 km).
* The top of the slab is the C₁ = 0.3 contour. The 0.5 contour is the midpoint
  of the interface, but numerical diffusion lowers the core value of C₁ to
  0.41–0.61 during the fastest phase of subduction (2.4–2.6 Myr), where the 0.5
  contour fragments. Above 5 Myr the core value is 0.94–0.98 and the two
  contours differ by less than one grid cell. The same threshold is therefore
  used everywhere, and the slab figures draw the same contour.
* The topography files store three columns (x, y, topography in m) and the x
  column is not sorted, so every reader sorts and de-duplicates it first. All
  profiles are then smoothed over 25 km before a minimum is taken, so that
  single-point spikes do not count as lows.
* `statistics` is read by column: `$1` timestep, `$2` time in years, `$16` RMS
  velocity, `$17` maximum velocity.
* All three runs share the same initial condition files, so the temperature and
  composition fields at t = 0 are identical. The dynamic topography at t = 0 is
  not, because it is computed from the stress and the stress depends on the
  crust viscosity.
