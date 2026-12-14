# Stage 5: ICON grid mapping

**Inputs.** `NOX_xgboost_005deg_2020_v4.nc`; MEIC provincial accounts 2021
(licensed); the CINEI package VOC speciation table (`cinei` on PyPI);
ICON grid files; HDD18 for the heating profile.

**Outputs.** On `$CINEI_WORK/icon-sens/inputs/oem`:
`VOCCO_NOXMEIC2021_DH_ZONDA_2021.nc` (5 km) and
`VOCCO_NOXMEIC2021_DH_R03B05_2021.nc` (50 km), the profile set `china_dh`; the S8 files `S8_OEM_MEIC2021_CINEI_R02B09.nc` and `..._R03B05.nc`.

**Inputs that are not in the repository.**
- `$HOME/cinei_package/cinei/data/VOC_fractions.csv`: the VOC speciation table of the
  `cinei` package (clone or unpack the package to `$HOME/cinei_package`).
- `$CINEI_WORK/cinei_v2.1/static/natural_earth/ne_10m_admin_0_countries.shp` (Natural Earth).
- `$CINEI_WORK/cinei_v2.1/static/emep_country_codes.yaml`: copy it from `05_icon_mapping/static/`.
- `$CINEI_WORK/icon-sens/inputs/xml/tracers_voc_*.xml` (read by the validators): copy them
  from `05_icon_mapping/xml/`.
- `$CINEI_WORK/caaba-mecca/speciation/s7_emission_factors.csv` and `species_map.csv`
  (read by `s8_speciation/build_s8_oem.py`): results of the box-model speciation work,
  not distributed here.
- ERA5 daily 2 m temperature from the DKRZ pool and the CDO paths are fixed in
  `heating_profile.py` and `geoscf_to_icon_bc.py` (Levante).

**Run (order).** From `05_icon_mapping/`:
```bash
mkdir -p logs voc/slurm/logs
sbatch slurm/products.sh               # the eight Python steps listed below
sbatch slurm/build_voc_oem.sh ZONDA <grid file>
sbatch slurm/co_oem_dh.sh              # final 5 km file
sbatch slurm/upscale_oem_r03b05.sh     # final 50 km file
python s8_speciation/build_s8_oem.py   # S8 classes, 50 km (defaults)
sbatch s8_speciation/build_inputs_ic_oem.sbatch   # S8 classes (5 km) and chemistry IC
```
`slurm/products.sh` runs, from `$CINEI_WORK/icon-sens` (the scripts write their
gate files to the relative path `voc/gates`):
```bash
python src/p2_nox_meic2021.py
python src/p2_v4_product.py --n-jobs 16
python src/p2_co_product.py
python src/heating_profile.py
python src/split_district_heating.py
python src/build_oem_profiles.py
python src/make_oem_profiles.py
python src/make_oem_profiles_china.py --in-dir inputs/oem --out-dir inputs/oem/china_dh \
    --json voc/gates/oem_profiles_china_dh.json
```
Each output file names its generator in its global attributes (not the
arguments). The profile set `china_dh` is the one the S8 runs use; the earlier
set `china` (without district heating) came from an earlier version of
`make_oem_profiles_china.py` and is not rebuilt. emiproc is not used.
