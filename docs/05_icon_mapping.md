# Stage 5: ICON grid mapping

**Inputs.** `NOX_xgboost_005deg_2020_v4.nc`; MEIC provincial accounts 2021
(licensed); the CINEI package VOC speciation table (`cinei` on PyPI);
ICON grid files; HDD18 for the heating profile.

**Outputs.** On `$CINEI_WORK/icon-sens/inputs/oem`:
`VOCCO_NOXMEIC2021_DH_ZONDA_2021.nc` (5 km) and
`VOCCO_NOXMEIC2021_DH_R03B05_2021.nc` (50 km), the profile sets `china` and
`china_dh`; the S8 files `S8_OEM_MEIC2021_CINEI_R02B09.nc` and `..._R03B05.nc`.

**Run (order).**
```bash
python src/p2_nox_meic2021.py
python src/p2_v4_product.py
python src/p2_co_product.py
python src/heating_profile.py
python src/split_district_heating.py
python src/build_oem_profiles.py
python src/make_oem_profiles.py
python src/make_oem_profiles_china.py
sbatch slurm/build_voc_oem.sh ZONDA <grid file>
sbatch slurm/co_oem_dh.sh              # final 5 km file
sbatch slurm/upscale_oem_r03b05.sh     # final 50 km file
sbatch s8_speciation/build_inputs_ic_oem.sbatch   # S8 classes (5 km) and chemistry IC
```
Each output file names its generator and arguments in its global attributes.
emiproc is not used.
