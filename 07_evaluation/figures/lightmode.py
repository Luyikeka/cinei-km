"""White-background slide variant (<NAME>_slide_light), as in anim2_nox_5km_vs_50km.py.

The slide layout (no title line, no footnote, time stamp kept), white figure,
text #222222, white below scale, masked cells #d9d9d9 (iconplot's full-version
grey), coasts, borders and the domain outline in thin dark grey. Only the h24-60
MP4 and the h28 PNG are written, no GIF. Nothing here changes the full or dark
_slide versions: the theme is set only in a "light" process.

  python -I <script>.py light still [HOUR]
  python -I <script>.py light frames NPROC
"""
import subprocess
from functools import partial
from multiprocessing import Pool

import matplotlib
from matplotlib.collections import LineCollection

import iconplot as ip

LIGHT_FG = "#222222"
LIGHT_LINE = "#4d4d4d"      # coasts, borders, domain outline: dark grey
LIGHT_PROV = "#9a9a9a"      # province lines, lighter
VERSION = (24, 60, "_h24-60")


def light_theme():
    """White-slide colours, set before any figure (inherited by the frame workers)."""
    matplotlib.rcParams.update({"figure.facecolor": "white", "savefig.facecolor": "white", "axes.facecolor": "white",
                                "text.color": LIGHT_FG, "axes.edgecolor": LIGHT_FG, "axes.labelcolor": LIGHT_FG,
                                "xtick.color": LIGHT_FG, "ytick.color": LIGHT_FG})

    def thin_dark(ax, line, prov):          # iconplot.overlay calls _lines(ax, "k", "0.5") on a light map
        for f, lw in zip(ip._features(), (0.4, 0.45)):
            ax.add_feature(f, facecolor="none", edgecolor=LIGHT_LINE, linewidth=lw, zorder=4)
        ax.add_geometries(ip.province_geoms(), crs=ip.PC, facecolor="none", edgecolor=LIGHT_PROV,
                          linewidth=0.25, zorder=3)
    ip._lines = thin_dark


def dark_outline(ax):
    """Recolour the domain outline drawn by iconplot.overlay."""
    for c in ax.collections:
        if isinstance(c, LineCollection):
            c.set_color(LIGHT_LINE)
            c.set_linewidth(0.6)


def _frame(render, frames, hour):
    return render(hour, frames / f"f_{hour:02d}.png", light=True)


def run_light(args, render, name, fps, still_hour):
    """light still [HOUR] | light frames NPROC: MP4 (iconplot.encode's x264 settings) + h28 PNG, no GIF."""
    light_theme()
    stem = name + "_slide_light"
    out = ip.ANIM / "out"
    mode, rest = args[0], args[1:]
    if mode == "frames":
        first, last, suffix = VERSION
        frames = out / "frames" / stem
        frames.mkdir(parents=True, exist_ok=True)
        with Pool(int(rest[0])) as pool:
            fams = pool.map(partial(_frame, render, frames), range(first, last + 1), chunksize=1)
        print(f"rendered {len(fams)} frames to {frames} (font {set(fams)})", flush=True)
        mp4 = out / f"{stem}{suffix}.mp4"
        subprocess.run([ip.FFMPEG, "-y", "-loglevel", "error", "-framerate", str(fps), "-start_number", str(first),
                        "-i", str(frames / "f_%02d.png"), "-frames:v", str(last - first + 1),
                        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18",
                        "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2", "-movflags", "+faststart", str(mp4)], check=True)
        print(f"wrote {mp4}  {mp4.stat().st_size / 1024 ** 2:.1f} MB, {fps} fps, "
              f"{last - first + 1} frames (h{first:02d}-h{last:02d})", flush=True)
        hour = still_hour
    elif mode == "still":
        hour = int(rest[0]) if rest else still_hour
    else:
        raise SystemExit(f"unknown light mode {mode}")
    path = out / f"{stem}_h{hour:02d}.png"
    fam = render(hour, path, light=True)
    print(f"wrote {path} (font {fam})", flush=True)
