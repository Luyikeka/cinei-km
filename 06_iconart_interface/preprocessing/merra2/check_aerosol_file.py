#!/usr/bin/env python3
"""Stage 1 checks of merra2/r02b09/merra2_aod550_r02b09_20210117-21.nc against the 50 km file (overnight_5km_m2aer.md).
1 same species, units, time axis; 2 no negative/NaN; 3 domain and region means per species at 19 Jan 04 UTC
(mean of the 03:30 and 04:30 records, as in merra2_to_r03b05.py) within 5 % (area-weighted, all cells in the box);
4 PNG of TOTEXTTAU on both grids. Exit 0 only if 1-3 pass."""
import os as _os  # site paths come from the environment, see config/paths.env.example
CINEI_WORK = _os.environ.get("CINEI_WORK", "/path/to/cinei_work")
import sys
import numpy as np
import netCDF4 as nc
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

S8 = CINEI_WORK + '/s8_icon'
F = {'50km': f'{S8}/merra2/r03b05/merra2_aod550_r03b05_20210117-21.nc', '5km': f'{S8}/merra2/r02b09/merra2_aod550_r02b09_20210117-21.nc'}
REGIONS = {'domain': None, 'NCP': (113., 120., 34., 41.), 'YRD': (118., 123., 29., 33.),
           'PRD': (112., 115.5, 21.5, 24.), 'Sichuan Basin': (102.5, 107.5, 28.5, 32.5)}       # scripts/cnemc_compare.py
VARS = ['BCEXTTAU', 'OCEXTTAU', 'SUEXTTAU', 'DUEXTTAU', 'SSEXTTAU', 'TOTEXTTAU']
ok = True
d = {k: nc.Dataset(f) for k, f in F.items()}
g = {k: nc.Dataset(d[k].grid) for k in d}
lat = {k: np.degrees(g[k]['clat'][:]) for k in d}
lon = {k: np.degrees(g[k]['clon'][:]) for k in d}
area = {k: np.asarray(g[k]['cell_area'][:], float) for k in d}
for k in d:
    print(f'{k}: {F[k]}\n   cells {lat[k].size}, lat {lat[k].min():.2f}..{lat[k].max():.2f}, lon {lon[k].min():.2f}..{lon[k].max():.2f}, area {area[k].sum() / 1e12:.4f} e6 km2')
# 1
vs = {k: sorted(v for v in d[k].variables if v != 'time') for k in d}
c1 = vs['50km'] == vs['5km'] == sorted(VARS)
c1 &= all(d['5km'][v].units == d['50km'][v].units and d['5km'][v].dimensions == d['50km'][v].dimensions and d['5km'][v].dtype == d['50km'][v].dtype for v in VARS)
t5, t50 = d['5km']['time'][:], d['50km']['time'][:]
c1 &= t5.shape == t50.shape and np.array_equal(t5, t50) and d['5km']['time'].units == d['50km']['time'].units
c1 &= int(d['5km'].ref_date) == int(d['50km'].ref_date) and d['5km'].dimensions['cell'].size == lat['5km'].size
print(f'check 1 species/units/dims/dtype/time axis/ref_date identical: {"PASS" if c1 else "FAIL"} ({len(t5)} times {t5[0]}..{t5[-1]} {d["5km"]["time"].units}; ref_date {d["5km"].ref_date})')
ok &= bool(c1)
# 2
c2 = True
k04 = [i for i, h in enumerate(t5) if h in (51.5, 52.5)]
m04 = {}
for v in VARS:
    x = np.asarray(d['5km'][v][:], np.float32)
    nbad, nneg = int((~np.isfinite(x)).sum()), int((x < 0).sum())
    c2 &= nbad == 0 and nneg == 0
    print(f'   {v}: non-finite {nbad}, negative {nneg}, min {x.min():.3e}, max {x.max():.3f}')
    m04[('5km', v)] = x[k04].mean(0).astype(float)
    m04[('50km', v)] = np.asarray(d['50km'][v][k04], float).mean(0)
sp = sum(m04[('5km', v)] for v in VARS[:5])
print(f'   max |sum(species) - TOTEXTTAU| at 19 Jan 04 UTC: {np.abs(sp - m04[("5km", "TOTEXTTAU")]).max():.2e}')
print(f'check 2 no negative, no NaN/Inf: {"PASS" if c2 else "FAIL"}')
ok &= c2
# 3
c3 = True
print('check 3: area-weighted mean AOD550 at 19 Jan 04 UTC, 5 km / 50 km (relative difference)')
for reg, box in REGIONS.items():
    row = f'   {reg:14s}'
    for v in VARS:
        m = {}
        for k in d:
            mk = np.ones(lat[k].size, bool) if box is None else (lon[k] >= box[0]) & (lon[k] <= box[1]) & (lat[k] >= box[2]) & (lat[k] <= box[3])
            m[k] = float((m04[(k, v)][mk] * area[k][mk]).sum() / area[k][mk].sum())
        rel = m['5km'] / m['50km'] - 1
        bad = abs(rel) > 0.05
        c3 &= not bad
        row += f' {v[:2]} {m["5km"]:.4f}/{m["50km"]:.4f} ({100 * rel:+.1f}%{" FAIL" if bad else ""})'
    print(row)
print(f'check 3 all means within 5 %: {"PASS" if c3 else "FAIL"}')
ok &= c3
# 4 picture
fig, ax = plt.subplots(2, 2, figsize=(15, 12))
for j, (ext, ttl) in enumerate((((70, 140, 10, 58), 'domain'), ((110, 123, 28, 42), 'east China zoom'))):
    for i, k in enumerate(('50km', '5km')):
        a = ax[j, i]
        mk = (lon[k] >= ext[0]) & (lon[k] <= ext[1]) & (lat[k] >= ext[2]) & (lat[k] <= ext[3])
        if k == '50km':
            vx, vy = np.degrees(g[k]['clon_vertices'][:]), np.degrees(g[k]['clat_vertices'][:])
            from matplotlib.collections import PolyCollection
            pc = PolyCollection(np.stack([vx[mk], vy[mk]], -1), array=m04[(k, 'TOTEXTTAU')][mk], cmap='viridis', clim=(0, 1.2))
            a.add_collection(pc); im = pc
        else:
            im = a.scatter(lon[k][mk], lat[k][mk], c=m04[(k, 'TOTEXTTAU')][mk], s=0.15 if j == 0 else 3.0, marker='s', linewidths=0, cmap='viridis', vmin=0, vmax=1.2, rasterized=True)
        a.set_xlim(ext[0], ext[1]); a.set_ylim(ext[2], ext[3])
        a.set_title(f'MERRA-2 TOTEXTTAU 19 Jan 04 UTC, {k} grid, {ttl}')
        fig.colorbar(im, ax=a, shrink=0.8)
fig.tight_layout()
out = sys.argv[1] if len(sys.argv) > 1 else 'aerosol_r02b09_vs_r03b05.png'
fig.savefig(out, dpi=130)
print('figure', out)
print('STAGE 1 CHECKS 1-3:', 'PASS' if ok else 'FAIL')
sys.exit(0 if ok else 1)
