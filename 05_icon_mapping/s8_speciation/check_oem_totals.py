#!/usr/bin/env python3
"""Step 3 gate: S8 emission totals per species, 5 km (R02B09) against the 50 km file (R03B05), within 1 %.
Species total = sum over GNFR categories (A..L, DH) of the per-cell flux x cell area. Reported for China
(country_ids == 156) and for the whole domain. The 50 km source is an area-weighted upscaling of the 5 km source."""
import os as _os  # site paths come from the environment, see config/paths.env.example
CINEI_WORK = _os.environ.get("CINEI_WORK", "/path/to/cinei_work")
import re, sys
import numpy as np, netCDF4 as nc
F5, F50 = sys.argv[1], sys.argv[2]
G5 = CINEI_WORK + '/grids/china_lam_zonda/zonda_output_china_lam_cinei_r02b09/data/DOM01/china_lam_cinei_r02b09_DOM01.nc'
G50 = CINEI_WORK + '/grids/china_lam_zonda_r03b05/zonda_output_china_lam_cinei_r03b05/data/DOM01/china_lam_cinei_r03b05_DOM01.nc'
def totals(f, g):
    d, a = nc.Dataset(f), np.asarray(nc.Dataset(g)['cell_area'][:], float)
    cid = np.asarray(d['country_ids'][:]).astype(int)
    t = {}
    for v in d.variables:
        m = re.match(r'(?:S8_)?([A-Z]+|DH)_([A-Z0-9]+)$', v) if v.startswith('S8_') else re.match(r'(NO|NO2|NOX|CO)_([A-Z]+)$', v)
        if not m or v == 'country_ids':
            continue
        sp = v.split('_')[-1] if v.startswith('S8_') else v.split('_')[0]
        x = np.asarray(d[v][:], float) * a * 86400 * 365 / 1e9          # Tg/yr
        t.setdefault(sp, [0., 0.]); t[sp][0] += x[cid == 156].sum(); t[sp][1] += x.sum()
    return t, int(d.dimensions['cell'].size), getattr(d, 'uuidOfHGrid', '')
t5, n5, u5 = totals(F5, G5); t50, n50, u50 = totals(F50, G50)
print(f'5 km {n5} cells uuid {u5}; 50 km {n50} cells uuid {u50}')
print(f"{'species':9s} {'China 5km':>11s} {'China 50km':>11s} {'diff':>8s} | {'domain 5km':>11s} {'domain 50km':>11s} {'diff':>8s}   [Tg/yr]")
worst = 0.
for sp in sorted(t50):
    c5, d5 = t5[sp]; c50, d50 = t50[sp]
    rc = (c5 / c50 - 1) if c50 else 0.; rd = (d5 / d50 - 1) if d50 else 0.
    worst = max(worst, abs(rc)) if c50 > 0 else worst
    print(f'{sp:9s} {c5:11.4f} {c50:11.4f} {100*rc:+7.2f}% | {d5:11.4f} {d50:11.4f} {100*rd:+7.2f}%')
print(f'worst China difference {100*worst:.2f} %: {"PASS" if worst <= 0.01 else "FAIL"} (limit 1 %)')
sys.exit(0 if worst <= 0.01 else 1)
