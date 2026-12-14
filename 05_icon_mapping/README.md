# 05 ICON grid mapping

From the 0.05° products to OEM emission files on the ICON grids
(zonda R02B09 5 km, R03B05 50 km), with temporal and vertical profiles and
the speciation to the S8 mechanism classes. Remapping uses CDO conservative
weights.

- `src/p2_nox_meic2021.py`, `p2_co_product.py`, `p2_v4_product.py`: 0.05° NOx
  (v4 spatial shape, 2021 totals), CO and NMVOC products.
- `src/heating_profile.py`, `split_district_heating.py`: district heating as
  its own category with a degree-day profile.
- `src/build_oem_profiles.py`, `make_oem_profiles.py`,
  `make_oem_profiles_china.py`: temporal and vertical profiles (`cinei/oem/constants.py`).
- `src/make_species_mapping.py`, `make_subsector_profile_map.py`,
  `meic_sector_crosswalk.py`, `build_voc_oem.py`: NMVOC speciation and the VOC
  OEM file.
- `src/build_co_oem.py`: adds CO and NOx; writes the final 5 km file.
- `src/upscale_oem_to_grid.py`: conservative upscaling to the 50 km grid.
- `src/validate_oem_inputs.py`, `check_oem_profiles_china.py`,
  `check_emis_mass_closure.py`: checks.
- `s8_speciation/`: molar factors GNFR x S8 class (`s8_oem_factors.csv`) and
  `build_s8_oem.py` (NO/NO2 split 90/10 by moles).
- `slurm/`: the batch calls that produced the final files.

Details: `docs/05_icon_mapping.md`.

`s8_speciation/s7_emission_factors.csv` and `s8_speciation/species_map.csv` are
the results of the box-model speciation work that `build_s8_oem.py` reads
(moles of each mechanism class per kg of sector NMVOC; species properties and
sector mass fractions). The VOC source profiles behind them come from the
`cinei` package v2.1.2 (`VOC_fractions.csv`, 82 species, 85 profiles). The MIR
and national mass-fraction columns of the original `species_map.csv` are left
out; `build_s8_oem.py` does not use them.
