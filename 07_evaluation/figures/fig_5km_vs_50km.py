"""S8 without aerosol at 5 km vs 50 km against CNEMC, one day: diurnal cycle and NMB bars.

Runs: S8_LBCFIX_48H (50 km, R03B05) and S8_5KM_LBCFIX_48H_R2 (5 km, R02B09), both
without aerosol, h24-h47 (08:00 19 Jan - 07:00 20 Jan Beijing). Same method as
fig_diurnal_s8_50km (imported): lowest model level at the cell containing each
station, CNEMC QC-passed and converted to ppb, stations with >= 20 of 24 valid
hours, hourly median over stations, NMB and R of the run's median against the
observed median.

Station selection is the same for both runs: stations outside the 50 km
relaxation zone (as in anim6/7 and the 50 km diurnal figure) whose 5 km cell is
inside the domain and outside the 5 km relaxation zone. Columns: all kept
stations except those in the Sichuan box, NCP, YRD, PRD, Sichuan.

The 5 km values at the station cells are read once from the archived run
(s8_icon/output, read-only) and cached in data/.

  python -I fig_5km_vs_50km.py      # four PNGs, the NMB/R table to stdout
"""
import os as _os  # site paths come from the environment, see config/paths.env.example
CINEI_WORK = _os.environ.get("CINEI_WORK", "/path/to/cinei_work")
import sys
from datetime import timedelta
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from netCDF4 import Dataset

sys.path.insert(0, str(Path(__file__).resolve().parent))
import anim6_s8_50km as a6  # noqa: E402
import fig_diurnal_s8_50km as fd  # noqa: E402
import iconplot as ip  # noqa: E402

RUN5 = "S8_5KM_LBCFIX_48H_R2"
OUT5 = Path(CINEI_WORK + "/s8_icon/output") / RUN5
CELLS5 = Path(CINEI_WORK + "/s8_icon/S8_5KM_LBCFIX_48H/inputs/cnemc_station_cells_r02b09.nc")
CACHE = a6.DATA / f"{RUN5}_jk80_h24-47_stations.npz"
STEM_DIURNAL, STEM_NMB = "diurnal_5km_vs_50km", "nmb_5km_vs_50km"
# run key: (run name, legend label, short label in the panel text)
RUNS = {"50": ("S8_LBCFIX_48H", "S8 50 km, no aerosol", "50 km"),
        "5": (RUN5, "S8 5 km, no aerosol", "5 km")}
COLOUR = {"50": fd.COLOUR["LBCFIX"], "5": "#7d4fd0"}      # blue as in the 50 km figures, purple
SICHUAN = fd.REGIONS["Sichuan Basin"]
REGIONS = {"All excl. Sichuan": None, **{k: v for k, v in fd.REGIONS.items() if v is not None}}
SHORT = dict(zip(REGIONS, ["All excl. Sichuan", "NCP", "YRD", "PRD", "Sichuan"]))
INK, INK2 = fd.INK, fd.INK2


def model5_at_cells(cells):
    """{var: (24 hours, stations)} 5 km lowest-level values in ppb at the given r02b09 cells, cached."""
    if CACHE.exists():
        z = np.load(CACHE)
        if np.array_equal(z["cells"], cells):
            return {v: z[v] for v in ("O3_full", "NO2_full", "CO_full")}
    with Dataset(ip.GRIDS["5km"]) as g:
        uuid = g.getncattr("uuidOfHGrid")
    out = {v: [] for v in ("O3_full", "NO2_full", "CO_full")}
    for h0 in range(24, 48, 6):           # 6-hourly files, hourly stamps, h24-h47
        t = a6.T0 + timedelta(hours=h0)
        with Dataset(OUT5 / f"{RUN5}_sfc_{t:%Y%m%dT%H%M%SZ}.nc") as d:
            assert d.getncattr("uuidOfHGrid") == uuid and list(d["height"][:]) == [80.0]
            stamps = [a6.T0 + timedelta(hours=h0 + k) for k in range(6)]
            days = np.asarray(d["time"][:], dtype=np.float64)
            assert np.allclose(days - 20210100, [s.day + s.hour / 24 for s in stamps], atol=1e-4)
            for v in out:
                out[v].append(np.asarray(d[v][:, 0, :], dtype=np.float64)[:, cells] * 1e9)
    out = {v: np.concatenate(x) for v, x in out.items()}
    np.savez(CACHE, cells=cells, **out)
    return out


def load():
    """Per species: station lon/lat, obs and both runs as (24, stations), for one common station set."""
    idx, lon, lat, times = a6.stations()          # outside the 50 km relaxation zone
    with Dataset(a6.CNEMC_CELLS) as c, Dataset(CELLS5) as c5:
        cell50 = np.asarray(c["cell"][:])
        assert np.allclose(c5["lon"][:], lon, equal_nan=True) and np.allclose(c5["lat"][:], lat, equal_nan=True)
        cell5 = np.ma.filled(c5["cell"][:], -1)
        refin5 = np.ma.filled(c5["refin_c_ctrl"][:], -1)
    in5 = (cell5[idx] >= 0) & ((refin5[idx] == 0) | (refin5[idx] > ip.RELAX_ROWS))
    print(f"stations outside the 50 km relaxation zone: {idx.size}; of these outside the 5 km one: {in5.sum()}")
    idx = idx[in5]
    m5 = model5_at_cells(cell5[idx])
    it = [times.index(a6.T0 + timedelta(hours=h)) for h in fd.HOURS]
    full = {}
    with Dataset(a6.CNEMC) as d:
        for sp, (var, raw, qc, _, factor) in fd.SPECIES.items():
            r = np.ma.filled(d[raw][:, it].astype(np.float64), np.nan)[idx].T
            q = np.asarray(d[qc][:, it])[idx].T
            full[sp] = np.where(q == 0, r * factor, np.nan)
    m50 = {v: fd.model_at_cells("LBCFIX", v, cell50[idx]) for v in ("O3_full", "NO2_full", "CO_full")}
    full["Ox"] = full["O3"] + full["NO2"]         # an hour counts only where both are valid
    for m in (m5, m50):
        m["Ox"] = m["O3_full"] + m["NO2_full"]
    data = {}
    for sp in fd.ROWS:
        var = "Ox" if sp == "Ox" else fd.SPECIES[sp][0]
        keep = np.isfinite(full[sp]).sum(axis=0) >= fd.MIN_VALID
        data[sp] = {"lon": lon[idx][keep], "lat": lat[idx][keep], "obs": full[sp][:, keep],
                    "50": m50[var][:, keep], "5": m5[var][:, keep]}
    return data


def select(d, reg):
    if reg == "All excl. Sichuan":
        return ~fd.in_box(d, SICHUAN)
    return fd.in_box(d, REGIONS[reg])


def panel_stats(d, sel):
    obs = d["obs"][:, sel]
    om = np.nanmedian(obs, axis=1)
    out = {"n": int(sel.sum()), "obs_med": om, "obs_q": np.nanpercentile(obs, [25, 75], axis=1)}
    for run in RUNS:
        mm = np.median(d[run][:, sel], axis=1)
        out[run] = mm
        out[run + "_nmb"] = (mm - om).sum() / om.sum()
        out[run + "_r"] = np.corrcoef(mm, om)[0, 1]
    return out


def compute(data):
    return {sp: {reg: panel_stats(data[sp], select(data[sp], reg)) for reg in REGIONS} for sp in fd.ROWS}


def report(stats):
    print("species  region             N     " + "   ".join(f"NMB / R {RUNS[r][2]:6s}" for r in RUNS))
    for sp, regs in stats.items():
        for reg, s in regs.items():
            print(f"  {sp:4s}  {SHORT[reg]:17s} {s['n']:5d}   "
                  + "   ".join(f"{s[r + '_nmb']:+6.0%} / {s[r + '_r']:5.2f}" for r in RUNS))


NOTE = ("One day: forecast hours 24-47, 08:00 19 Jan - 07:00 20 Jan Beijing (day 1 is spin-up). Lowest model level at "
        "each station's cell; both runs without aerosol.\nCNEMC QC-passed, ppb at 298.15 K, 1013.25 hPa; stations with "
        ">= 20 of 24 valid hours (Ox: both species valid). Same stations for both runs: outside the 50 km and the "
        "5 km relaxation zones.\nLines: median over the stations of each panel; grey band: 25-75 % of the observations. "
        "NMB and R: each run's hourly median against the observed median (24 values).")


def diurnal(stats, path, slide=False):
    family = ip.set_font()
    if slide:
        fig = plt.figure(figsize=(13.333, 7.5))
        left, right, top, bottom, hgap, wgap = 0.055, 0.995, 0.86, 0.13, 0.04, 0.022
    else:
        fig = plt.figure(figsize=(19.5, 13.5))
        left, right, top, bottom, hgap, wgap = 0.045, 0.995, 0.905, 0.09, 0.04, 0.022
    fig.patch.set_facecolor("white")
    ncol, nrow = len(REGIONS), len(fd.ROWS)
    w = (right - left - wgap * (ncol - 1)) / ncol
    h = (top - bottom - hgap * (nrow - 1)) / nrow
    fs = 7.0 if slide else 9.0
    for i, sp in enumerate(fd.ROWS):
        regs = stats[sp]
        ymax = max(max(s["obs_q"][1].max(), *(s[r].max() for r in RUNS)) for s in regs.values()) \
            * (1.6 if slide else 1.4)                     # room for the text box
        for j, (reg, s) in enumerate(regs.items()):
            ax = fig.add_axes([left + j * (w + wgap), top - (i + 1) * h - i * hgap, w, h])
            x = np.arange(24)
            ax.fill_between(x, s["obs_q"][0], s["obs_q"][1], color=fd.OBS_FILL, lw=0, zorder=1)
            ax.plot(x, s["obs_med"], color=fd.OBS_LINE, lw=2.0, zorder=3)
            for run in RUNS:
                ax.plot(x, s[run], color=COLOUR[run], lw=2.0, zorder=4)
            ax.set_xlim(0, 23)
            ax.set_ylim(0, ymax)
            ax.set_xticks(range(0, 24, 3))
            ax.set_xticklabels([f"{(hh + 8) % 24:02d}" for hh in fd.HOURS[::3]])
            ax.grid(axis="y", color="#e6e6e6", lw=0.6, zorder=0)
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
            for side in ("left", "bottom"):
                ax.spines[side].set_color("#9a9a9a")
            ax.tick_params(colors=INK2, labelsize=fs, length=3)
            if j:
                ax.set_yticklabels([])
            else:
                ax.set_ylabel(f"{sp} [ppb]", fontsize=fs + 1.5, color=INK)
            if i == nrow - 1:
                ax.set_xlabel("Beijing local time [h], 19 → 20 Jan", fontsize=fs + 0.5, color=INK)
            else:
                ax.set_xticklabels([])
            if i == 0:
                ax.set_title(reg, fontsize=fs + 3, weight="bold", color=INK, loc="left", pad=6)
            txt = f"N = {s['n']}\n" + "\n".join(
                f"{RUNS[r][2]}: NMB {s[r + '_nmb']:+.0%}, R {s[r + '_r']:.2f}" for r in RUNS)
            ax.text(0.02, 0.97, txt, transform=ax.transAxes, va="top", ha="left", fontsize=fs - 0.5,
                    color=INK, linespacing=1.3,
                    bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="none", alpha=0.8), zorder=6)
    handles = [Line2D([], [], color=fd.OBS_LINE, lw=2, label="CNEMC median"),
               Patch(color=fd.OBS_FILL, label="CNEMC 25-75 %"),
               *(Line2D([], [], color=COLOUR[r], lw=2, label=RUNS[r][1]) for r in RUNS)]
    title = "Diurnal cycle on one day, 19-20 Jan 2021: S8 without aerosol at 5 km vs 50 km, vs CNEMC"
    fig.text(left, 0.955 if slide else 0.965, title, fontsize=15 if slide else 14, weight="bold", color=INK)
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(left - 0.005, 0.935 if slide else 0.95), ncol=4,
               frameon=False, fontsize=9 if slide else 10, handlelength=2.0, columnspacing=1.6)
    fig.text(left, 0.012, NOTE, fontsize=8, color=INK2, linespacing=1.45)
    fig.savefig(path, dpi=300, facecolor="white")
    plt.close(fig)
    return family


PANELS = ["O3", "NO2", "Ox"]


def bars(stats, path, slide=False):
    family = ip.set_font()
    fig = plt.figure(figsize=(13.333, 7.5) if slide else (15.0, 6.6))
    fig.patch.set_facecolor("white")
    left, right, top, bottom, wgap = (0.06, 0.995, 0.80, 0.14, 0.05) if slide else (0.05, 0.995, 0.80, 0.17, 0.045)
    w = (right - left - wgap * (len(PANELS) - 1)) / len(PANELS)
    runs = list(RUNS)
    vals = {sp: np.array([[stats[sp][reg][r + "_nmb"] * 100 for r in runs] for reg in REGIONS]) for sp in PANELS}
    lo = min(0.0, min(v.min() for v in vals.values()))
    hi = max(0.0, max(v.max() for v in vals.values()))
    pad = 0.12 * (hi - lo)
    bw = 0.36
    fs = 10 if slide else 9.5
    for k, sp in enumerate(PANELS):
        ax = fig.add_axes([left + k * (w + wgap), bottom, w, top - bottom])
        x = np.arange(len(REGIONS))
        for j, r in enumerate(runs):
            v = vals[sp][:, j]
            xs = x + (j - 0.5) * bw
            ax.bar(xs, v, width=bw * 0.92, color=COLOUR[r], zorder=3)
            for xi, vi in zip(xs, v):
                ax.text(xi, vi + (1.2 if vi >= 0 else -1.2), f"{vi:+.0f}", ha="center",
                        va="bottom" if vi >= 0 else "top", fontsize=fs - 2.5, color=INK2)
        ax.axhline(0, color=INK, lw=1.0, zorder=4)
        ax.set_xticks(x)
        ax.set_xticklabels(["All excl.\nSichuan", "NCP", "YRD", "PRD", "Sichuan"], fontsize=fs, color=INK)
        ax.set_ylim(lo - pad, hi + pad)
        ax.grid(axis="y", color="#e6e6e6", lw=0.6, zorder=0)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color("#9a9a9a")
        ax.tick_params(colors=INK2, labelsize=fs - 1, length=3)
        if k:
            ax.set_yticklabels([])
        else:
            ax.set_ylabel("NMB against CNEMC [%]", fontsize=fs + 1, color=INK)
        ax.set_title(sp, fontsize=fs + 4, weight="bold", color=INK, loc="left", pad=6)
    handles = [Patch(color=COLOUR[r], label=RUNS[r][1]) for r in runs]
    title = "Normalised mean bias against CNEMC, one day (19-20 Jan 2021): S8 without aerosol, 5 km vs 50 km"
    fig.text(left, 0.94, title, fontsize=15 if slide else 14, weight="bold", color=INK)
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(left - 0.005, 0.915), ncol=2, frameon=False,
               fontsize=fs + 0.5, handlelength=1.6, columnspacing=2.0)
    note = ("NMB of each run's hourly station median against the observed median, forecast hours 24-47 (08:00 19 Jan - "
            "07:00 20 Jan Beijing). Lowest model level at each station's cell;\nsame stations for both runs (outside "
            "both relaxation zones, >= 20 of 24 valid hours; Ox: both species valid). CNEMC QC-passed, ppb at "
            "298.15 K, 1013.25 hPa.")
    fig.text(left, 0.015, note, fontsize=8 if slide else 8.5, color=INK2, linespacing=1.45)
    fig.savefig(path, dpi=300, facecolor="white")
    plt.close(fig)
    return family


if __name__ == "__main__":
    stats = compute(load())
    report(stats)
    for stem, fn in ((STEM_DIURNAL, diurnal), (STEM_NMB, bars)):
        for path, slide in ((fd.OUT / f"{stem}.png", False), (fd.OUT / f"{stem}_slide_light.png", True)):
            print(f"wrote {path} (font {fn(stats, path, slide)})")
