"""Diurnal cycle of near-surface O3, NO2, CO and Ox = O3 + NO2: S8 at 50 km, three aerosol set-ups, vs CNEMC, one day.

Window: h24-h47 of S8_LBCFIX_48H, S8_M2AER_48H and S8_AERX_48H (2021-01-19 00 UTC to 23 UTC),
which gives each Beijing local hour exactly once (08:00 on 19 Jan to 07:00 on
20 Jan), plotted in forecast order. Day 1 (h00-h23) is spin-up and h48 would repeat 08:00,
so both are left out.

Model: lowest model level, sampled at the r03b05 cell that contains each
station (s8_icon/inputs/cnemc_station_cells_r03b05.nc), stations in the
relaxation zone dropped: the same matching as the station circles in anim6/7.
Obs: CNEMC hourly values as reported (ug/m3, CO mg/m3), QC flag 0 only,
converted here to ppb at 298.15 K and 1013.25 hPa. A station is kept per
species if it has valid obs in >= 20 of the 24 hours; for Ox an hour counts only
where both O3 and NO2 are valid.

Per panel: obs median over stations with 25-75 % shading, and the median over
the same stations of each run; NMB and R of each run's hourly median against
the obs median (24 values).

  python -I fig_diurnal_s8_50km.py      # both PNGs, statistics to stdout
"""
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
import iconplot as ip  # noqa: E402

OUT = ip.ANIM / "out"
STEM = "diurnal_o3_no2_co_s8_50km"
HOURS = list(range(24, 48))
MIN_VALID = 20
# run key: (run name, legend label, short label in the panel text)
RUNS = {"LBCFIX": ("S8_LBCFIX_48H", "S8, no aerosol", "no aerosol"),
        "M2AER": ("S8_M2AER_48H", "S8, MERRA-2 aerosol", "MERRA-2"),
        "AERX": ("S8_AERX_48H", "S8, Tegen ×2.86 (tuned at one NCP site)", "Tegen ×2.86")}
COLOUR = {"LBCFIX": "#2a78d6", "M2AER": "#008300", "AERX": "#eb6834"}   # dataviz palette blue, green, orange
OBS_LINE, OBS_FILL = "#3a3a3a", "#c8c8c8"
INK, INK2 = "#222222", "#555555"

# molar volume at the CNEMC reference state (298.15 K, 1013.25 hPa) in L/mol
R_GAS, T_REF, P_REF = 8.314462618, 298.15, 101325.0
VM = R_GAS * T_REF / P_REF * 1000.0
# species: model variable, CNEMC raw and QC variables, molar mass [g/mol], raw-to-ppb factor, label
SPECIES = {
    "O3": ("O3_full", "o3_raw", "qc_o3", 48.00, VM / 48.00),
    "NO2": ("NO2_full", "no2_raw", "qc_no2", 46.0055, VM / 46.0055),
    "CO": ("CO_full", "co_raw", "qc_co", 28.01, VM / 28.01 * 1000.0),   # mg/m3 -> ppm -> ppb
}
ROWS = list(SPECIES) + ["Ox"]      # Ox = O3 + NO2, fourth row
# regions: station longitude/latitude inside the box (REPORT section 15.4)
REGIONS = {"All stations": None,
           "North China Plain": (113.0, 120.0, 34.0, 41.0),
           "Yangtze River Delta": (118.0, 123.0, 29.0, 33.0),
           "Pearl River Delta": (112.0, 115.5, 21.5, 24.0),
           "Sichuan Basin": (102.5, 107.5, 28.5, 32.5)}


def model_file(run, var):
    if run == "M2AER":                     # one extract with O3, NO2 and CO, h24-h47
        return a6.DATA / f"{RUNS[run][0]}_jk80_h24-47.nc"
    if var == "CO_full":
        return a6.DATA / f"{RUNS[run][0]}_jk80_h24-48_CO.nc"
    return a6.DATA / f"{RUNS[run][0]}_jk80_h00-48.nc"


def model_at_cells(run, var, cells):
    """(24 hours, stations) model values in ppb at the stations' cells."""
    with Dataset(model_file(run, var)) as d:
        fh = list(d["forecast_hour"][:])
        rows = [fh.index(h) for h in HOURS]
        assert d.getncattr("uuidOfHGrid") == ip.load_grid("50km")[2]
        return np.asarray(d[var][rows, :], dtype=np.float64)[:, cells] * 1e9


def load():
    """Station table and, per species, obs and model arrays (24, stations) for the kept stations."""
    idx, lon, lat, times = a6.stations()          # stations outside the relaxation zone, as in anim6
    with Dataset(a6.CNEMC_CELLS) as c:
        cell = np.asarray(c["cell"][:])
    it = [times.index(a6.T0 + timedelta(hours=h)) for h in HOURS]
    data, full = {}, {}
    with Dataset(a6.CNEMC) as d:
        for sp, (var, raw, qc, _, factor) in SPECIES.items():
            r = np.ma.filled(d[raw][:, it].astype(np.float64), np.nan)[idx].T
            q = np.asarray(d[qc][:, it])[idx].T
            obs = np.where(q == 0, r * factor, np.nan)
            # the processed file holds the same conversion (ppb, CO in ppm): check it
            proc = np.ma.filled(d[sp.lower()][:, it].astype(np.float64), np.nan)[idx].T
            ok = np.isfinite(obs)
            assert np.array_equal(ok, np.isfinite(proc))
            assert np.allclose(obs[ok], proc[ok] * (1000.0 if sp == "CO" else 1.0), rtol=1e-4)
            full[sp] = obs
            keep = ok.sum(axis=0) >= MIN_VALID
            st = idx[keep]
            data[sp] = {"lon": lon[st], "lat": lat[st], "obs": obs[:, keep],
                        **{run: model_at_cells(run, var, cell[st]) for run in RUNS}}
    # Ox = O3 + NO2: an hour counts only where both are valid; stations with >= MIN_VALID such hours
    obs = full["O3"] + full["NO2"]
    keep = np.isfinite(obs).sum(axis=0) >= MIN_VALID
    st = idx[keep]
    data["Ox"] = {"lon": lon[st], "lat": lat[st], "obs": obs[:, keep],
                  **{run: model_at_cells(run, "O3_full", cell[st]) + model_at_cells(run, "NO2_full", cell[st])
                     for run in RUNS}}
    return data


def in_box(d, box):
    if box is None:
        return np.ones(d["lon"].size, bool)
    w, e, s, n = box
    return (d["lon"] >= w) & (d["lon"] <= e) & (d["lat"] >= s) & (d["lat"] <= n)


def panel_stats(d, sel):
    obs = d["obs"][:, sel]                      # rows h24..h47 = 08:00 19 Jan .. 07:00 20 Jan Beijing
    om = np.nanmedian(obs, axis=1)
    out = {"n": int(sel.sum()), "obs_med": om, "obs_q": np.nanpercentile(obs, [25, 75], axis=1)}
    for run in RUNS:
        mm = np.median(d[run][:, sel], axis=1)
        out[run] = mm
        out[run + "_nmb"] = (mm - om).sum() / om.sum()
        out[run + "_r"] = np.corrcoef(mm, om)[0, 1]
    return out


def compute(data):
    return {sp: {reg: panel_stats(data[sp], in_box(data[sp], box)) for reg, box in REGIONS.items()}
            for sp in ROWS}


def report(stats):
    print(f"CNEMC reference state 298.15 K, 1013.25 hPa: molar volume {VM:.4f} L/mol")
    for sp, (_, raw, _, m, f) in SPECIES.items():
        unit = "mg/m3" if sp == "CO" else "ug/m3"
        print(f"  {sp}: M {m} g/mol, 1 {unit} = {f:.5f} ppb")
    print(f"kept: valid obs in >= {MIN_VALID} of 24 hours (h24-h47, 08:00 19 Jan - 07:00 20 Jan Beijing); "
          "Ox: hours with both O3 and NO2 valid")
    for reg, box in REGIONS.items():
        b = "all kept stations outside the relaxation zone" if box is None else \
            f"{box[0]}-{box[1]} E, {box[2]}-{box[3]} N"
        print(f"  {reg}: {b}")
    print("species  region               N     " + "   ".join(f"NMB/R {RUNS[r][2]:12s}" for r in RUNS))
    for sp, regs in stats.items():
        for reg, s in regs.items():
            print(f"  {sp:4s}  {reg:20s} {s['n']:5d}   "
                  + "   ".join(f"{s[r + '_nmb']:+6.0%} / {s[r + '_r']:5.2f}    " for r in RUNS))


TITLE = ("Diurnal cycle on one day, 19-20 Jan 2021 (Beijing time): near-surface O3, NO2, CO and Ox, "
         "S8 at 50 km vs CNEMC stations")
CAPTION = (
    "One day only: forecast hours 24-47 of the 48 h runs (19 Jan 00 UTC - 23 UTC) give each Beijing local hour once, "
    "08:00 on 19 Jan to 07:00 on 20 Jan, shown in forecast order. Day 1 is spin-up.\n"
    "Model: ICON-ART with the reduced MECCA mechanism S8, 50 km (R03B05), lowest model level (~20 m layer), at the cell "
    "containing each station. Three runs: no aerosol (S8_LBCFIX_48H), MERRA-2 AOD unscaled (S8_M2AER_48H)\nand the "
    "Tegen climatology x 2.86 (S8_AERX_48H); aerosol scale factor constrained at one NCP site, so NCP is not an "
    "independent test for the Tegen run. Aerosol acts on photolysis only (meteorology identical).\n"
    "Cloud-J fixed optics: SSA at the NCP cell ≈0.90 (MERRA-2 run), ≈0.94 (Tegen); MERRA-2's own value 0.86 is not confirmed by AERONET (XiangHe Level 2 on 20 Jan: 0.94 at 440 nm).\nObs: CNEMC hourly values, QC-passed, converted to ppb at 298.15 K and 1013.25 hPa; "
    "stations with valid obs in >= 20 of 24 hours (Ox = O3 + NO2: hours with both valid).\n"
    "Lines: median over the stations of each panel; grey band: 25-75 % of the observations. NMB and R: each run's "
    "hourly median against the observed median (24 values). A 50 km cell dilutes urban NOx.")


def figure(stats, path, slide=False):
    family = ip.set_font()
    if slide:
        fig = plt.figure(figsize=(13.333, 7.5))
        left, right, top, bottom, hgap, wgap = 0.055, 0.995, 0.86, 0.14, 0.04, 0.022
    else:
        fig = plt.figure(figsize=(19.5, 13.5))
        left, right, top, bottom, hgap, wgap = 0.045, 0.995, 0.905, 0.12, 0.04, 0.022
    fig.patch.set_facecolor("white")
    ncol, nrow = len(REGIONS), len(ROWS)
    w = (right - left - wgap * (ncol - 1)) / ncol
    h = (top - bottom - hgap * (nrow - 1)) / nrow
    fs = 7.0 if slide else 9.0
    for i, sp in enumerate(ROWS):
        regs = stats[sp]
        ymax = max(max(s["obs_q"][1].max(), *(s[r].max() for r in RUNS)) for s in regs.values()) \
            * (2.0 if slide else 1.55)                    # room for the text box
        for j, (reg, s) in enumerate(regs.items()):
            ax = fig.add_axes([left + j * (w + wgap), top - (i + 1) * h - i * hgap, w, h])
            x = np.arange(24)
            ax.fill_between(x, s["obs_q"][0], s["obs_q"][1], color=OBS_FILL, lw=0, zorder=1)
            ax.plot(x, s["obs_med"], color=OBS_LINE, lw=2.0, zorder=3)
            for run in RUNS:
                ax.plot(x, s[run], color=COLOUR[run], lw=2.0, zorder=4)
            ax.set_xlim(0, 23)
            ax.set_ylim(0, ymax)
            ax.set_xticks(range(0, 24, 3))            # h24, h27, ..., h45
            ax.set_xticklabels([f"{(h + 8) % 24:02d}" for h in HOURS[::3]])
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
    handles = [Line2D([], [], color=OBS_LINE, lw=2, label="CNEMC median"),
               Patch(color=OBS_FILL, label="CNEMC 25-75 %"),
               *(Line2D([], [], color=COLOUR[r], lw=2, label=RUNS[r][1]) for r in RUNS)]
    if slide:
        fig.text(left, 0.955, "Diurnal cycle on one day, 19-20 Jan 2021: S8 at 50 km vs CNEMC",
                 fontsize=15, weight="bold", color=INK)
        fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(left - 0.005, 0.935), ncol=5,
                   frameon=False, fontsize=9, handlelength=2.0, columnspacing=1.3)
        fig.text(left, 0.012, "One day: forecast hours 24-47, 08:00 19 Jan - 07:00 20 Jan Beijing. Lowest model level "
                 "at each station's cell; CNEMC QC-passed, ppb at 298.15 K, 1013.25 hPa. Aerosol acts on photolysis "
                 "only (meteorology identical).\nTegen scale factor constrained at one NCP site, so NCP is not an "
                 "independent test for it.\nCloud-J fixed optics: SSA at the NCP cell ≈0.90 (MERRA-2 run), ≈0.94 (Tegen); MERRA-2's own value 0.86 is not confirmed by AERONET (XiangHe Level 2 on 20 Jan: 0.94 at 440 nm).",
                 fontsize=8, color=INK2)
    else:
        fig.text(left, 0.965, TITLE, fontsize=14, weight="bold", color=INK)
        fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(left - 0.005, 0.95), ncol=5,
                   frameon=False, fontsize=10, handlelength=2.2, columnspacing=1.8)
        fig.text(left, 0.012, CAPTION, fontsize=8, color=INK2, linespacing=1.45)
    fig.savefig(path, dpi=300, facecolor="white")
    plt.close(fig)
    return family


if __name__ == "__main__":
    stats = compute(load())
    report(stats)
    for path, slide in ((OUT / f"{STEM}.png", False), (OUT / f"{STEM}_slide_light.png", True)):
        fam = figure(stats, path, slide)
        print(f"wrote {path} (font {fam})")
