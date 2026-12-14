"""Shared plotting pieces for the ICON-ART hourly animations.

Fields are drawn on the native ICON triangles (matplotlib tripcolor, one
colour per cell, vertex coordinates from the grid file); nothing is remapped.
The 12-row lateral relaxation zone (refin_c_ctrl 1 to 12) is drawn in solid
light grey instead of the field. Values below the colour scale are white, and a
dark line marks the edge of the model domain, so "zero" and "outside" differ.
"""
import os as _os  # site paths come from the environment, see config/paths.env.example
CINEI_WORK = _os.environ.get("CINEI_WORK", "/path/to/cinei_work")
import subprocess
from datetime import datetime, timedelta
from functools import lru_cache, partial
from multiprocessing import Pool
from pathlib import Path

import cartopy.crs as ccrs
import cartopy.feature as cfeature
import fiona
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from matplotlib.collections import LineCollection
from matplotlib.path import Path as MplPath
from matplotlib.tri import Triangulation
from netCDF4 import Dataset
from shapely.geometry import Polygon, shape

ANIM = Path(CINEI_WORK + "/anim")
GRIDS = {
    "5km": CINEI_WORK + "/grids/china_lam_zonda/zonda_output_china_lam_cinei_r02b09/"
           "data/DOM01/china_lam_cinei_r02b09_DOM01.nc",
    "50km": CINEI_WORK + "/grids/china_lam_zonda_r03b05/zonda_output_china_lam_cinei_r03b05/"
            "data/DOM01/china_lam_cinei_r03b05_DOM01.nc",
}
GADM = [CINEI_WORK + "/cinei_v2.1/static/gadm/gadm41_CHN_1.shp"]
RELAX_ROWS = 12
PROJ = ccrs.LambertConformal(central_longitude=105.0, central_latitude=35.0,
                             standard_parallels=(25.0, 47.0))
PC = ccrs.PlateCarree()
RELAX_GREY = "#d9d9d9"
# colours of the slide deck; the _slide variants use them for background and text
SLIDE_BG, SLIDE_FG = "#121821", "#E8ECF1"
SLIDE_MASK = "#3a4250"  # masked ring on the slides
_slide = False  # set by slide_theme()


def slide_theme():
    """Slide colours for the _slide variants (inherited by the frame workers).

    Figure and map background SLIDE_BG, masked ring SLIDE_MASK, below-scale
    cells SLIDE_BG, light text and light overlay lines.
    """
    global _slide
    _slide = True
    matplotlib.rcParams.update({
        "figure.facecolor": SLIDE_BG, "savefig.facecolor": SLIDE_BG, "axes.facecolor": SLIDE_BG,
        "text.color": SLIDE_FG, "axes.edgecolor": SLIDE_FG, "axes.labelcolor": SLIDE_FG,
        "xtick.color": SLIDE_FG, "ytick.color": SLIDE_FG})


def set_font():
    """Arial from anim/fonts if present, else Liberation Sans (draft only)."""
    fonts = sorted((ANIM / "fonts").glob("Arial*.ttf"))
    family = "Arial"
    if not fonts:
        fonts = sorted((Path.home() / ".fonts").glob("LiberationSans-*.ttf"))
        family = "Liberation Sans"
    if not fonts:
        raise SystemExit("no Arial in anim/fonts and no Liberation Sans in ~/.fonts")
    for f in fonts:
        font_manager.fontManager.addfont(str(f))
    matplotlib.rcParams["font.family"] = family
    return family


@lru_cache(maxsize=None)
def load_grid(res):
    """Triangulation in map coordinates plus the relaxation-zone mask."""
    with Dataset(GRIDS[res]) as g:
        vlon = np.rad2deg(g["vlon"][:].astype(np.float64))
        vlat = np.rad2deg(g["vlat"][:].astype(np.float64))
        tri = g["vertex_of_cell"][:].T.astype(np.int64) - 1  # 1-based in the file
        refin = g["refin_c_ctrl"][:]
        uuid = g.getncattr("uuidOfHGrid")
    xyz = PROJ.transform_points(PC, vlon, vlat)
    triang = Triangulation(xyz[:, 0], xyz[:, 1], tri)
    relax = (refin >= 1) & (refin <= RELAX_ROWS)
    extent = (triang.x.min(), triang.x.max(), triang.y.min(), triang.y.max())  # map coordinates
    return triang, relax, uuid, extent


def outline_segments(triang, cells=None):
    """Segments of the outer edge of a set of cells: edges used by one of them only."""
    t = triang.triangles if cells is None else triang.triangles[cells]
    e = np.sort(np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]]), axis=1)
    uniq, count = np.unique(e, axis=0, return_counts=True)
    edge = uniq[count == 1]
    return np.stack([np.column_stack([triang.x[edge[:, k]], triang.y[edge[:, k]]]) for k in (0, 1)], axis=1)


@lru_cache(maxsize=None)
def domain_outline(res):
    return outline_segments(load_grid(res)[0])


@lru_cache(maxsize=None)
def province_geoms():
    geoms = []
    for path in GADM:
        with fiona.open(path) as src:
            geoms += [shape(f["geometry"]).simplify(0.01) for f in src]
    return geoms


def base_map(ax, res, grey, extent=None):
    """Extent (map coordinates; default the whole domain) and the grey masked cells underneath."""
    triang, _, _, dom = load_grid(res)
    x0, x1, y0, y1 = dom if extent is None else extent
    pad = 0.01 * (x1 - x0)
    ax.set_extent([x0 - pad, x1 + pad, y0 - pad, y1 + pad], crs=PROJ)
    mask = SLIDE_MASK if _slide else RELAX_GREY
    ax.tripcolor(triang, facecolors=np.where(grey, 1.0, np.nan), cmap=matplotlib.colors.ListedColormap([mask]),
                 vmin=0, vmax=1, rasterized=True, zorder=1)
    return triang


@lru_cache(maxsize=None)
def domain_path(res):
    """The domain edge as one closed path in map coordinates (its boundary edges chained into a ring)."""
    triang = load_grid(res)[0]
    t = triang.triangles
    e = np.sort(np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]]), axis=1)
    uniq, count = np.unique(e, axis=0, return_counts=True)
    nbr = {}
    for a, b in uniq[count == 1]:
        nbr.setdefault(a, []).append(b)
        nbr.setdefault(b, []).append(a)
    start = prev = next(iter(nbr))
    ring, cur = [start], nbr[start][0]
    while cur != start:
        ring.append(cur)
        prev, cur = cur, nbr[cur][0] if nbr[cur][0] != prev else nbr[cur][1]
    assert len(ring) == len(nbr), "domain edge is not a single ring"
    return MplPath(np.column_stack([triang.x[ring], triang.y[ring]]), closed=False)


def _features():
    return [cfeature.NaturalEarthFeature("physical", "coastline", "10m"),
            cfeature.NaturalEarthFeature("cultural", "admin_0_boundary_lines_land", "50m")]


def _lines(ax, line, prov):
    for f, lw in zip(_features(), (0.5, 0.6)):
        ax.add_feature(f, facecolor="none", edgecolor=line, linewidth=lw, zorder=4)
    ax.add_geometries(province_geoms(), crs=PC, facecolor="none", edgecolor=prov, linewidth=0.3, zorder=3)


@lru_cache(maxsize=None)
def _inside_geoms(res):
    """Coast and border lines, and province outlines, cut to the domain, in map coordinates.

    Cut here because cartopy's feature artists ignore a matplotlib clip path.
    """
    ring = domain_path(res).vertices
    dom = Polygon(ring).buffer(0)
    ll = PC.transform_points(PROJ, ring[:, 0], ring[:, 1])
    box = [ll[:, 0].min(), ll[:, 0].max(), ll[:, 1].min(), ll[:, 1].max()]

    def cut(geoms):
        out = []
        for g in geoms:
            g = PROJ.project_geometry(g, PC).intersection(dom)
            if not g.is_empty:
                out.append(g)
        return out
    return ([cut(f.intersecting_geometries(box)) for f in _features()],
            cut([g.boundary for g in province_geoms()]))


def _lines_inside(ax, res, line, prov):
    (coast, admin0), provs = _inside_geoms(res)
    for geoms, lw in ((coast, 0.5), (admin0, 0.6)):
        ax.add_geometries(geoms, crs=PROJ, facecolor="none", edgecolor=line, linewidth=lw, zorder=4.5)
    ax.add_geometries(provs, crs=PROJ, facecolor="none", edgecolor=prov, linewidth=0.3, zorder=3.5)


def overlay(ax, outline, light_lines=False, light_inside=None):
    """Domain outline, coasts, borders, provinces.

    Light lines for a dark map: everywhere with `light_lines` or on the slides,
    or only inside the domain `light_inside` (a resolution key), dark outside.
    """
    light = light_lines or _slide
    ax.add_collection(LineCollection(outline, colors="0.85" if light else "0.15", linewidths=0.8, zorder=5))
    if light:
        _lines(ax, "0.8", "0.55")
    else:
        _lines(ax, "k", "0.5")
        if light_inside is not None:
            _lines_inside(ax, light_inside, "0.8", "0.6")
    # unlabelled 10-degree graticule: cartopy 0.20 puts longitude labels on the
    # left edge of a Lambert map as well, where they collide with the latitudes
    ax.gridlines(draw_labels=False, xlocs=range(60, 160, 10), ylocs=range(0, 70, 10),
                 linewidth=0.3, color="0.5", alpha=0.6, linestyle=":")


def draw_field(ax, res, values, norm, cmap, grey=None, extent=None, outline=None, under="background",
               light_lines=False, light_inside=False):
    """Field on the native triangles; `grey` cells (default: the 12-row relaxation zone) masked grey.

    `outline` is the line drawn around the shown area (default: the model domain edge).
    `under` colours values below the scale; None keeps the colour map's own end
    (for diverging maps); "background" is white, or SLIDE_BG on the slides.
    `light_lines` draws the overlay in light grey, for a colour map whose centre
    is dark; `light_inside` only inside the domain.
    """
    if grey is None:
        grey = load_grid(res)[1]
    triang = base_map(ax, res, grey, extent)
    vals = np.where(grey, np.nan, values)
    if isinstance(norm, matplotlib.colors.LogNorm):
        # a log norm masks values <= 0, which would leave holes; draw them as "under"
        vals = np.where(np.isfinite(vals), np.maximum(vals, norm.vmin * 1e-3), np.nan)
    cmap = matplotlib.colormaps[cmap].copy() if isinstance(cmap, str) else cmap.copy()
    if under == "background":
        under = SLIDE_BG if _slide else "white"
    if under is not None:
        cmap.set_under(under)
    pc = ax.tripcolor(triang, facecolors=vals, norm=norm, cmap=cmap, rasterized=True, zorder=2)
    overlay(ax, domain_outline(res) if outline is None else outline, light_lines,
            res if light_inside else None)
    return pc


def time_label(t0, hour):
    utc = t0 + timedelta(hours=int(hour))
    bjt = utc + timedelta(hours=8)
    return (f"{utc:%Y-%m-%d %H:%M} UTC  |  {bjt:%Y-%m-%d %H:%M} Beijing (UTC+8)  |  "
            f"forecast hour {int(hour):02d}")


def read_slice(path, name, hour):
    """One hour of one variable from an anim/data extract."""
    with Dataset(path) as d:
        hours = d["forecast_hour"][:]
        i = int(np.flatnonzero(hours == hour)[0])
        return np.ma.filled(d[name][i, :].astype(np.float64), np.nan), d.getncattr("uuidOfHGrid")


@lru_cache(maxsize=None)
def interior_of_coarse():
    """5 km cells that are outside both relaxation zones, decided by containment.

    A 5 km cell counts as interior when it is outside its own 12-row zone and its
    centre lies in a 50 km cell that is outside the 50 km 12-row zone. Used to
    show both panels of the 5 km vs 50 km comparison over the same area.
    """
    tri5, relax5, _, _ = load_grid("5km")
    tri50, relax50, _, _ = load_grid("50km")
    t = tri5.triangles
    cx, cy = tri5.x[t].mean(axis=1), tri5.y[t].mean(axis=1)
    host = tri50.get_trifinder()(cx, cy)
    inside = host >= 0
    ok = np.zeros(len(t), dtype=bool)
    ok[inside] = ~relax50[host[inside]]
    return ok & ~relax5


GIF_MAX_BYTES = 15 * 1024 ** 2
FFMPEG = str(ANIM / "env" / "bin" / "ffmpeg")


def encode(frames, stem, first, last, fps=4):
    """frames/f_HH.png for HH = first..last -> stem.mp4 and stem.gif (GIF <= 15 MB)."""
    nframes = last - first + 1
    src = ["-framerate", str(fps), "-start_number", str(first), "-i", str(frames / "f_%02d.png"),
           "-frames:v", str(nframes)]
    mp4, gif = stem.with_suffix(".mp4"), stem.with_suffix(".gif")
    subprocess.run([FFMPEG, "-y", "-loglevel", "error", *src, "-c:v", "libx264", "-pix_fmt", "yuv420p",
                    "-crf", "18", "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2", "-movflags", "+faststart", str(mp4)],
                   check=True)
    for width in (100000, 1600, 1400, 1200, 1000, 900, 800, 700):  # native width first, then smaller until under the cap
        vf = (f"scale='min({width},iw)':-1:flags=lanczos,split[a][b];"
              f"[a]palettegen=max_colors=192:stats_mode=full[p];[b][p]paletteuse=dither=none")
        subprocess.run([FFMPEG, "-y", "-loglevel", "error", *src, "-vf", vf, "-loop", "0", str(gif)], check=True)
        if gif.stat().st_size <= GIF_MAX_BYTES:
            break
    else:
        raise SystemExit(f"{gif} still above {GIF_MAX_BYTES} bytes at width {width}")
    for f in (mp4, gif):
        print(f"wrote {f}  {f.stat().st_size / 1024 ** 2:.1f} MB", flush=True)
    gw = subprocess.run([FFMPEG.replace("ffmpeg", "ffprobe"), "-v", "error", "-select_streams", "v:0",
                         "-show_entries", "stream=width", "-of", "csv=p=0", str(gif)],
                        check=True, capture_output=True, text=True).stdout.strip()
    print(f"GIF width {gw} px, {fps} fps, {nframes} frames (h{first:02d}-h{last:02d})", flush=True)


def _render_frame(render, frames, slide, hour):
    return render(hour, frames / f"f_{hour:02d}.png", slide=slide)


def run(argv, render, name, hours, versions, fps, still_hour):
    """Command line shared by the animation scripts.

      still [HOUR] [slide]   one PNG
      frames NPROC [slide]   every hour, GIF + MP4 per version, then the still
      encode [slide]         GIF + MP4 per version from frames already rendered
    "slide" writes the <name>_slide variant: no title line and no footnote, slide colours.
    """
    mode, args = argv[1], argv[2:]
    slide = "slide" in args
    args = [a for a in args if a != "slide"]
    stem = name + ("_slide" if slide else "")
    if slide:
        slide_theme()
    out = ANIM / "out"
    frames = out / "frames" / stem
    if mode == "encode":
        for first, last, suffix in versions:
            encode(frames, out / f"{stem}{suffix}", first, last, fps)
        return
    if mode == "frames":
        frames.mkdir(parents=True, exist_ok=True)
        with Pool(int(args[0])) as pool:
            fams = pool.map(partial(_render_frame, render, frames, slide), hours, chunksize=1)
        print(f"rendered {len(fams)} frames to {frames} (font {set(fams)})", flush=True)
        for first, last, suffix in versions:
            encode(frames, out / f"{stem}{suffix}", first, last, fps)
        hour = still_hour
    elif mode == "still":
        hour = int(args[0]) if args else still_hour
    else:
        raise SystemExit(f"unknown mode {mode}")
    path = out / f"{stem}_h{hour:02d}.png"
    fam = render(hour, path, slide=slide)
    print(f"wrote {path} (font {fam})", flush=True)
