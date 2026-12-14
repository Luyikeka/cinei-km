# recipes_gee: recovered GEE-side recipes (added 2026-10-03)

- `L3_NO2/` : read-only clone of https://earthengine.googlesource.com/users/<gee-user>/L3_NO2
  (gitignored; never commit or push inside it). 10 commits, 2023-05-03 .. 2026-07-08.
- `frozen/<script>@<sha>.js` : `git show <sha>:<script>` of the revision current for the matching
  Drive export (see table). Read-only copies.
- `chat_*.js` : candidate recipes recovered from chat history for the 2026-04-29, 05-02 and 05-05
  batches; status "chat-candidate, unverified" in feature_inventory.csv.

| script | only revision (UTC) | matching Drive export(s) (UTC) | covers |
|---|---|---|---|
| newfeatures | 7300999 2026-06-09 20:54 | gee_exports 2026-06-08 22:54-23:32 (gppd_points, ghs_built_v, ghs_pop, sea, ntl_blackmarble, dw_classes) | new_ntl_blackmarble (+6 textures), new_ghs_built_v, new_ghs_pop, new_sea_frac, new_dist_coast_km, new_dw_*, new_pp_* (table) |
| LST_dem_winter | 3a835a2 2026-06-10 10:10 | none (no Export call; YRD visualisation) | nothing; NOT the exporter of MODIS_LST_winter_005deg (2026-05-02 16:18) |
| TROPOMI_detect_powerplant | 2985db6 2026-06-04 14:44 | gee_exports china_coalplants_no2_check.csv 2026-06-04 14:35 | diagnostic table only |
| TROPOMI_detect_powerplant (copy) | 684a1fb 2026-06-04 16:46 "with Landsat" | exports description china_coalplants_features_v3 (not on Drive); china_coalplants_features_km.csv 2026-06-05 is a later unsaved variant | diagnostic table only |
| virtual | 87c6928 2023-05-03 | none | unrelated (NRTI NO2 preview) |
| afri_newfeatures | 66fe6b7 2026-07-07 | none (file is 0 bytes) | nothing |

Caveat on "revision current at export time": every script has a single saved revision, and for
newfeatures it was saved ~22 h AFTER the exports; the Code Editor may have run an unsaved variant.
The earlier 2026-06-08 19:34-19:38 exports (v21_005_sea_frac, v21_005_pointsources,
v21_005_dist_coast) are not produced by any saved revision (they are not used by the table).
