"""Animation 6: 50 km S8/MECCA run S8_LBCFIX_48H, near-surface O3 and NO2 against CNEMC stations.

Two panels as in animation 2: O3 (left) and NO2 (right) on the native 50 km
triangles, lowest model level, the 50 km run's 12-row relaxation zone masked
grey. CNEMC stations are overlaid as circles on the same colour scale, at the
same UTC hour, QC-passed values only (qc_* = 0; the file holds NaN otherwise).

Units: the output of the MECCA tracers is a volume mixing ratio in mol mol-1
(s8_icon/REPORT.md section 5: prognostic kg/kg, written with POST_OP_SCALE
amd/1000/mol_weight), so ppb = value * 1e9. CNEMC o3/no2 are already in ppb
(converted from ug m-3 at 25 C, 101.325 kPa by the processing script).

Stations: positions from the processed CNEMC file; the containing r03b05 cell
and its refin_c_ctrl from s8_icon/inputs/cnemc_station_cells_r03b05.nc (the
REPORT section 15.3 mapping). A station is drawn when its cell is outside the
relaxation zone (refin_c_ctrl 0 or > 12), i.e. inside the shown area.

  python -I anim6_s8_50km.py still [HOUR] [slide]
  python -I anim6_s8_50km.py frames NPROC [slide]
  python -I anim6_s8_50km.py light still [HOUR] | light frames NPROC
"""
import os as _os  # site paths come from the environment, see config/paths.env.example
CINEI_WORK = _os.environ.get("CINEI_WORK", "/path/to/cinei_work")
import sys
from datetime import datetime, timedelta
from functools import lru_cache
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LogNorm, Normalize
from netCDF4 import Dataset

sys.path.insert(0, str(Path(__file__).resolve().parent))
import iconplot as ip  # noqa: E402
import lightmode  # noqa: E402

NAME = "anim6_s8_50km"
DATA = ip.ANIM / "data"
SRC = DATA / "S8_LBCFIX_48H_jk80_h00-48.nc"
CNEMC = Path(CINEI_WORK + "/obs/cnemc/processed/cnemc_2021-01.nc")
CNEMC_CELLS = Path(CINEI_WORK + "/s8_icon/inputs/cnemc_station_cells_r03b05.nc")
T0 = datetime(2021, 1, 18)
HOURS = range(0, 49)
# encoded versions; h24-48 is day 2, after the day-1 cold start (REPORT 15.2)
VERSIONS = [(0, 48, ""), (24, 48, "_h24-48")]
STILL_HOUR = 28  # 2021-01-19 04 UTC, 12 Beijing time, day 2
FPS = 4
lightmode.VERSION = (24, 48, "_h24-48")   # this run ends at h48; the module default is h24-60

# (model variable, CNEMC variable, panel label, norm, ticks, colour-bar extend)
PANELS = [("O3_full", "o3", "O3", Normalize(0, 80), [0, 10, 20, 30, 40, 50, 60, 70, 80], "max"),
          ("NO2_full", "no2", "NO2", LogNorm(0.5, 80), [0.5, 1, 2, 5, 10, 20, 50, 80], "both")]
CMAP = {"O3": "viridis", "NO2": "magma_r"}
SLIDE_CMAP = {"O3": "viridis", "NO2": "magma"}
FOOTNOTE = (
    "ICON-ART with the reduced MECCA mechanism, S8: 41 variable species (31 transported), 102 reactions; run S8_LBCFIX_48H: "
    "50 km (R03B05), lowest model level (~20 m layer), native triangles,\ninstantaneous at HH:00 UTC; "
    "grey: 12-row lateral relaxation zone (masked); white: NO2 below 0.5 ppb. Model mol/mol × 10⁹ = ppb.\n"
    "Lateral boundaries and initial state from GEOS-CF (17 species; the others start from zero or MECCA defaults). "
    "Cold start 2021-01-18 00 UTC: day 1 is spin-up.\n"
    "Emissions: MEIC 2021 NOx (emitted 90/10 % NO/NO2 by moles) and CO, CINEI NMVOC, 12 GNFR sectors plus "
    "district heating, mainland China only.\n"
    "Circles: CNEMC surface stations (all types), QC-passed hourly values at the same UTC hour, "
    "converted from µg/m³ at 25 °C; stations in the masked zone not shown.\n"
    "A 50 km cell dilutes urban NOx (weaker NO titration, modelled O3 high). Cloud-J in this run has no aerosol; "
    "with AERONET-constrained aerosol (run S8_AERX_48H) the day-2 afternoon (12-15 Beijing time) O3 excess\n"
    "over the NCP, against the CNEMC stations, falls from +14.0 to +2.7 ppb.")
TITLE = "S8 chemistry at 50 km: near-surface O3 and NO2 against CNEMC stations"
RUN_LABEL = "S8 50 km"          # panel titles from h01 on; h00 is the GEOS-CF initial state
SPINUP = range(1, 25)           # frames labelled "spin-up (day 1)" in the header
SLIDE_NOTE = None               # optional short caption on the _slide and _slide_light versions
# station circle edge: "A" thin black on the full and _slide_light versions, "B" very thin white
# on the dark _slide versions (chosen 2026-11-17)
CIRCLE_EDGE = {"A": ("black", 0.4), "B": ("white", 0.3)}
MARKER = 28                     # station circle area [pt^2]

# figure size, (bottom, height) of the maps, colour-bar (bottom, height), y of the time stamp
LAYOUT = {False: ((12.0, 6.9), (0.265, 0.61), (0.20, 0.020), 0.915),
          True: ((12.0, 5.4), (0.205, 0.68), (0.115, 0.026), 0.95)}


def masks():
    """Grey mask, extent and outline of the 50 km interior (as the 50 km panel of animation 2)."""
    tri, relax, _, _ = ip.load_grid("50km")
    outline = ip.outline_segments(tri, ~relax)
    xs, ys = outline[..., 0], outline[..., 1]
    return relax, (xs.min(), xs.max(), ys.min(), ys.max()), outline


@lru_cache(maxsize=None)
def stations():
    """lon, lat of the stations inside the shown area, and the CNEMC time axis as datetimes."""
    with Dataset(CNEMC) as d, Dataset(CNEMC_CELLS) as c:
        lon = np.ma.filled(d["lon"][:].astype(float), np.nan)
        lat = np.ma.filled(d["lat"][:].astype(float), np.nan)
        assert np.allclose(c["lon"][:], lon, equal_nan=True) and np.allclose(c["lat"][:], lat, equal_nan=True)
        refin = c["refin_c_ctrl"][:]
        assert "hours since 2020-12-31 16:00:00" in d["time"].units
        times = [datetime(2020, 12, 31, 16) + timedelta(hours=int(h)) for h in d["time"][:]]
    keep = np.isfinite(lon) & ((refin == 0) | (refin > ip.RELAX_ROWS))
    return np.flatnonzero(keep), lon, lat, times


def obs(name, hour):
    """QC-passed CNEMC values (ppb) at the model's UTC stamp, for the stations shown."""
    idx, lon, lat, times = stations()
    it = times.index(T0 + timedelta(hours=hour))
    with Dataset(CNEMC) as d:
        v = np.ma.filled(d[name][:, it].astype(float), np.nan)[idx]
    ok = np.isfinite(v)
    return lon[idx][ok], lat[idx][ok], v[ok]


def source_label(hour):
    """What the model field is: the GEOS-CF initial state at h00, the run afterwards."""
    return "initial state (GEOS-CF)" if hour == 0 else RUN_LABEL


def header(fig, x, y, hour, fontsize=9.5):
    """Time stamp, followed on day 1 by a bold spin-up label."""
    t = fig.text(x, y, ip.time_label(T0, hour), fontsize=fontsize)
    if hour in SPINUP:
        fig.canvas.draw()                   # the stamp's width is known only after a draw
        box = t.get_window_extent().transformed(fig.transFigure.inverted())
        fig.text(box.x1 + 0.012, y, "spin-up (day 1)", fontsize=fontsize + 0.5, weight="bold",
                 color="#ffb347" if ip._slide else "#c0392b")


def circles(ax, x, y, v, cmap, norm, size=MARKER):
    """Station circles on the model's colour scale, filled, with the CIRCLE edge."""
    if isinstance(norm, LogNorm):
        v = np.maximum(v, norm.vmin * 1e-3)           # below scale drawn in the "under" colour, as the cells
    edge, width = CIRCLE_EDGE["B" if ip._slide else "A"]
    ax.scatter(x, y, c=v, s=size, cmap=cmap, norm=norm, edgecolors=edge, linewidths=width,
               transform=ip.PC, zorder=6)


def render(hour, path, slide=False, light=False):
    family = ip.set_font()
    grey, extent, outline = masks()
    size, (bottom, height), (cb_bottom, cb_height), ytime = LAYOUT[slide or light]
    fig = plt.figure(figsize=size, dpi=150)
    for k, (var, oname, label, norm, ticks, extend) in enumerate(PANELS):
        vals, uuid = ip.read_slice(SRC, var, hour)
        assert uuid == ip.load_grid("50km")[2]
        ax = fig.add_axes([0.02 + 0.49 * k, bottom, 0.47, height], projection=ip.PROJ)
        cmap = (SLIDE_CMAP if slide else CMAP)[label]
        pc = ip.draw_field(ax, "50km", vals * 1e9, norm, cmap, grey=grey, extent=extent, outline=outline)
        if light:
            lightmode.dark_outline(ax)
        x, y, v = obs(oname, hour)
        circles(ax, x, y, v, pc.cmap, norm)
        ax.set_title(f"{label}: {source_label(hour)} and CNEMC stations ({len(v)})", fontsize=11,
                     weight="bold", loc="left", pad=4)
        cax = fig.add_axes([0.075 + 0.49 * k, cb_bottom, 0.36, cb_height])
        cb = fig.colorbar(pc, cax=cax, orientation="horizontal", extend=extend)
        cb.ax.set_title(f"{label}, lowest model level / station  [ppb]", fontsize=9, pad=4)
        cb.ax.tick_params(labelsize=8)
        cb.set_ticks(ticks)
        cb.set_ticklabels([f"{t:g}" for t in ticks])
    header(fig, 0.02, ytime, hour)
    if not (slide or light):
        fig.text(0.02, 0.955, TITLE, fontsize=13, weight="bold")
        fig.text(0.02, 0.012, FOOTNOTE, fontsize=6.8, color="0.3", linespacing=1.4)
    elif SLIDE_NOTE:
        fig.text(0.02, 0.015, SLIDE_NOTE, fontsize=7.5, color="0.72" if ip._slide else "#555555",
                 linespacing=1.4)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return family


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "light":
        lightmode.run_light(sys.argv[2:], render, NAME, FPS, STILL_HOUR)
    else:
        ip.run(sys.argv, render, NAME, HOURS, VERSIONS, FPS, STILL_HOUR)
