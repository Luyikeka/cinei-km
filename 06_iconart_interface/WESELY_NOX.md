# NOx dry deposition: reactivity factors after Wesely (1989)

The generated tracer XML (`xml/mecca_tracers.xml` and the `_lbc`, `_hadv22`
variants) carries the reactivity factor `reac` = 1 for NO2 and NO. In the
Wesely (1989) surface-resistance scheme this factor (f0) is 0.1 for NO2 and
0 for NO (Wesely, 1989, Table 2); with 1, both species deposit like a highly
reactive gas such as ozone. The `_depnox` files correct the two values.
Nothing else differs between a file and its `_depnox` twin. The effective
Henry constants (`heff`: NO2 0.01, NO 0.002 M atm-1) already agree with the
same table and are unchanged.

```diff
--- xml/mecca_tracers_S8_lbc_hadv22.xml          (5 km; same for xml/mecca_tracers_S8_lbc.xml, 50 km)
+++ xml/mecca_tracers_S8_lbc_hadv22_depnox.xml   (5 km; same for xml/mecca_tracers_S8_lbc_depnox.xml, 50 km)
@@ line 621, <meccatracer id="NO2"> @@
     <idep type="int">1</idep>
     <heff type="real">0.01</heff>
-    <reac type="real">1</reac>
+    <reac type="real">0.1</reac>
@@ line 686, <meccatracer id="NO"> @@
     <heff type="real">0.002</heff>
-    <reac type="real">1</reac>
+    <reac type="real">0</reac>
```

The change was made by hand in the XML. The default of 1 comes from the tracer
parameter table (`mechanism/mech/s8_tracer_params.txt`, written by
`mechanism/build_species_table.py`); set the two values there to make the
generated XML carry them.

Reference: Wesely, M. L. (1989): Parameterization of surface resistances to
gaseous dry deposition in regional-scale numerical models, Atmos. Environ., 23,
1293-1304, https://doi.org/10.1016/0004-6981(89)90153-4.
