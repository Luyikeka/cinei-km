#!/usr/bin/env python3
"""CDO grid description of the CELL grid of an ICON grid file (logic of icon-sens/scripts/build_emissions_for_grid.py
cell_griddes, re-implemented here because that helper writes into icon-sens): dump every grid CDO sees, keep the one
whose gridsize is the cell count, drop 'uri' lines. Usage: make_griddes.py <icon_grid.nc> <out.txt>"""
import subprocess, sys
import netCDF4 as nc
grid, out = sys.argv[1], sys.argv[2]
ncell = len(nc.Dataset(grid).dimensions['cell'])
txt = subprocess.run(['cdo', 'griddes', grid], check=True, capture_output=True, text=True).stdout
want = [b for b in txt.split('#\n# gridID') if f'gridsize  = {ncell}' in b]
assert want, f'no grid with {ncell} cells in {grid}'
body = want[0][want[0].index('gridtype'):]
body = '\n'.join(l for l in body.splitlines() if not l.lstrip().startswith('uri') and 'http' not in l)
open(out, 'w').write(body + '\n')
print(f'{out}: {ncell} cells from {grid}')
