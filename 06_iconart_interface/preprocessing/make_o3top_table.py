#!/usr/bin/env python3
"""O3 column table for patch 07 (Cloud-J ozone above the ICON model top).

Source: CMIP6 UReading-CCMI-1-0 vmro3 (input4MIPs, on /pool), mean of the
Januaries 2010-2014, as used for JVAL case B in REPORT section 9.
For each native grid point in a box around the R03B05 domain, the O3 column
above each pressure of a fine log-p grid is integrated with the same
piecewise-constant layers as analyse_part2.o3_clim_column_above().

Output (free-format text, read by art_o3top_init in mo_art_photolysis.f90):
  comment line
  nlat nlon np
  lat(1:nlat) [deg N], lon(1:nlon) [deg E], p(1:np) [Pa, increasing]
  col(1:np) for each (lon, lat), lon fastest after p  [molec cm-2]
"""
import os as _os  # site paths come from the environment, see config/paths.env.example
CINEI_WORK = _os.environ.get("CINEI_WORK", "/path/to/cinei_work")
import sys
import numpy as np
import netCDF4 as nc

O3CLIM = ('/pool/data/ICON/grids/public/mpim/independent/ozone_cmip6_forcing/UReading-CCMI-1-0/atmos/mon/vmro3/gn/'
          'v20160711/vmro3_input4MIPs_ozone_CMIP_UReading-CCMI-1-0_gn_200001-201412.nc')
M_AIR, NA, G, DU = 28.9644e-3, 6.02214076e23, 9.80665, 2.6867e16
BOX = (60., 150., 5., 65.)                       # lon W, lon E, lat S, lat N (domain 76-134E, 17-53N)
P_GRID = np.exp(np.linspace(np.log(50.), np.log(60000.), 80))   # 0.5-600 hPa, Pa


def main(out):
    d = nc.Dataset(O3CLIM)
    la, lo, pl = d['lat'][:], d['lon'][:], d['plev'][:] * 100.
    assert d['vmro3'].units in ('mole mole-1', 'mol mol-1', '1'), d['vmro3'].units
    jj = np.where((la >= BOX[2]) & (la <= BOX[3]))[0]
    ii = np.where((lo >= BOX[0]) & (lo <= BOX[1]))[0]
    tt = [k for k in range(d.dimensions['time'].size) if k % 12 == 0 and k >= 120]   # Januaries 2010-2014
    assert len(tt) == 5
    v = np.mean([d['vmro3'][k, :, jj[0]:jj[-1] + 1, ii[0]:ii[-1] + 1] for k in tt], 0)   # (plev, lat, lon)
    order = np.argsort(pl)                       # top -> bottom
    pl, v = pl[order], v[order]
    pe = np.concatenate([[0.], 0.5 * (pl[1:] + pl[:-1]), [pl[-1]]])
    lay = v * np.diff(pe)[:, None, None] / G / M_AIR * NA / 1e4      # molec cm-2 per layer
    cum = np.concatenate([np.zeros((1,) + lay.shape[1:]), np.cumsum(lay, 0)])   # column above pe
    col = np.empty((P_GRID.size,) + lay.shape[1:])
    for n, p in enumerate(P_GRID):               # exact for piecewise-constant layers
        k = np.searchsorted(pe, p) - 1
        col[n] = cum[k] + lay[k] * (p - pe[k]) / (pe[k + 1] - pe[k])
    lat, lon = la[jj], lo[ii]
    with open(out, 'w') as fh:
        fh.write(f'# O3 column above p [molec cm-2], CMIP6 UReading-CCMI-1-0 Jan 2010-2014 mean; make_o3top_table.py\n')
        fh.write(f'{lat.size} {lon.size} {P_GRID.size}\n')
        for a in (lat, lon, P_GRID):
            fh.write(' '.join(f'{x:.6f}' for x in a) + '\n')
        for j in range(lat.size):
            for i in range(lon.size):
                fh.write(' '.join(f'{x:.5e}' for x in col[:, j, i]) + '\n')
    # checks against REPORT section 9 (columns above the 15.07 km top)
    for (y, x, ptop, ref) in ((19.74, 133.75, 13090., 203.), (37.04, 117.03, 11930., 261.)):
        j, i = int(np.argmin(abs(lat - y))), int(np.argmin(abs(lon - x)))
        c = np.interp(np.log(ptop), np.log(P_GRID), col[:, j, i]) / DU
        print(f'{y}N {x}E above {ptop/100:.1f} hPa: {c:.0f} DU (section 9: {ref:.0f}); total {cum[-1, j, i]/DU:.0f} DU')
    print(f'wrote {out}: {lat.size} x {lon.size} x {P_GRID.size}')


if __name__ == '__main__':
    sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else CINEI_WORK + '/s8_icon/inputs/o3top_cmip6_jan.txt'))
