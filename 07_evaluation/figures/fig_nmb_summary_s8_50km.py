"""NMB summary of the S8 50 km runs against CNEMC: grouped bars, panels O3 / NO2 / Ox.

Numbers come from fig_diurnal_s8_50km (imported): the NMB of each run's hourly
station median against the observed median over the 24 hours h24-h47, for all
kept stations and the four regions. One day only (19-20 Jan 2021).

  python -I fig_nmb_summary_s8_50km.py      # both PNGs, the table to stdout
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fig_diurnal_s8_50km as fd  # noqa: E402
import iconplot as ip  # noqa: E402

STEM = "nmb_summary_s8_50km"
PANELS = ["O3", "NO2", "Ox"]
GROUPS = {"All stations": "All", "North China Plain": "NCP", "Yangtze River Delta": "YRD",
          "Pearl River Delta": "PRD", "Sichuan Basin": "Sichuan"}
assert list(GROUPS) == list(fd.REGIONS)


def figure(stats, path, slide=False):
    family = ip.set_font()
    fig = plt.figure(figsize=(13.333, 7.5) if slide else (15.0, 6.6))
    fig.patch.set_facecolor("white")
    left, right, top, bottom, wgap = (0.06, 0.995, 0.80, 0.13, 0.05) if slide else (0.05, 0.995, 0.80, 0.17, 0.045)
    w = (right - left - wgap * (len(PANELS) - 1)) / len(PANELS)
    runs = list(fd.RUNS)
    vals = {sp: np.array([[stats[sp][reg][r + "_nmb"] * 100 for r in runs] for reg in GROUPS]) for sp in PANELS}
    lo = min(v.min() for v in vals.values())
    hi = max(v.max() for v in vals.values())
    pad = 0.12 * (hi - lo)
    bw = 0.26
    fs = 10 if slide else 9.5
    for k, sp in enumerate(PANELS):
        ax = fig.add_axes([left + k * (w + wgap), bottom, w, top - bottom])
        x = np.arange(len(GROUPS))
        for j, r in enumerate(runs):
            v = vals[sp][:, j]
            ax.bar(x + (j - 1) * bw, v, width=bw * 0.92, color=fd.COLOUR[r], zorder=3)
            for xi, vi in zip(x + (j - 1) * bw, v):
                ax.text(xi, vi + (1.2 if vi >= 0 else -1.2), f"{vi:+.0f}", ha="center",
                        va="bottom" if vi >= 0 else "top", fontsize=fs - 3, color=fd.INK2)
        ax.axhline(0, color=fd.INK, lw=1.0, zorder=4)
        ax.set_xticks(x)
        ax.set_xticklabels(list(GROUPS.values()), fontsize=fs, color=fd.INK)
        ax.set_ylim(lo - pad, hi + pad)
        ax.grid(axis="y", color="#e6e6e6", lw=0.6, zorder=0)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color("#9a9a9a")
        ax.tick_params(colors=fd.INK2, labelsize=fs - 1, length=3)
        if k:
            ax.set_yticklabels([])
        else:
            ax.set_ylabel("NMB against CNEMC [%]", fontsize=fs + 1, color=fd.INK)
        ax.set_title(sp, fontsize=fs + 4, weight="bold", color=fd.INK, loc="left", pad=6)
    handles = [Patch(color=fd.COLOUR[r], label=fd.RUNS[r][1]) for r in runs]
    title = "Normalised mean bias against CNEMC, one day (19-20 Jan 2021): S8 at 50 km, three aerosol set-ups"
    fig.text(left, 0.94, title, fontsize=15 if slide else 14, weight="bold", color=fd.INK)
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(left - 0.005, 0.915), ncol=3, frameon=False,
               fontsize=fs + 0.5, handlelength=1.6, columnspacing=2.0)
    note = ("NMB of each run's hourly station median against the observed median, forecast hours 24-47 (08:00 19 Jan - "
            "07:00 20 Jan Beijing). Lowest model level at each station's cell; CNEMC QC-passed, ppb at 298.15 K, "
            "1013.25 hPa;\nstations with >= 20 of 24 valid hours (Ox: both species valid). Aerosol acts on photolysis "
            "only (meteorology identical). Tegen scale factor constrained at one NCP site, so NCP is not an "
            "independent test for it.")
    fig.text(left, 0.015, note, fontsize=8 if slide else 8.5, color=fd.INK2, linespacing=1.45)
    fig.savefig(path, dpi=300, facecolor="white")
    plt.close(fig)
    return family


if __name__ == "__main__":
    stats = fd.compute(fd.load())
    print("NMB [%]         " + "  ".join(f"{fd.RUNS[r][2]:>12s}" for r in fd.RUNS))
    for sp in PANELS:
        for reg, short in GROUPS.items():
            s = stats[sp][reg]
            print(f"  {sp:4s} {short:8s} N {s['n']:5d}  " + "  ".join(f"{s[r + '_nmb'] * 100:+12.1f}" for r in fd.RUNS))
    for path, slide in ((fd.OUT / f"{STEM}.png", False), (fd.OUT / f"{STEM}_slide_light.png", True)):
        print(f"wrote {path} (font {figure(stats, path, slide)})")
