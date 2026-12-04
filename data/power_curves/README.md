# Power curve sources

Each turbine in `data/turbine_specs.json` has a `power_curve_type` and a
`power_curve_source`. There are three types:

| Type | Turbines | Where the curve comes from |
|---|---|---|
| `published` | Enercon E-126 EP4, GE 2.5-120, Nordex N100/2500, Senvion MM92, Vestas V126-3.45, Vestas V90-2.0 | Open Energy Database (oedb) wind turbine library, read at runtime from `oedb_power_curves.csv` in this folder |
| `empirical` | Siemens SWT-2.3-VS-82 | Fitted to Hill of Towie SCADA by `scripts/fit_power_curve.py`; stored inline in `turbine_specs.json` |
| `generic` | GE 1.5sle, Goldwind GW121/2500, Senvion MM82, Siemens SWT-2.3-93, Sinovel SL1500/82, Vestas V110-2.0 | Placeholder cubic, not a manufacturer curve; no public, redistributable curve was found |

## Published curves: oedb extract

- Files: `oedb_power_curves.csv` (power in W, one row per turbine type, one
  column per wind speed in m/s; an empty cell means that speed is not in the
  curve) and `oedb_turbine_data.csv` (the matching metadata rows; the `source`
  column names where each curve was taken from: manufacturer sites,
  wind-turbine-models.com, windenergie-im-binnenland.de).
- Taken from the copy of the library that windpowerlib redistributes:
  GitHub `wind-python/windpowerlib`, commit `191d8ca894d6d830997630fa3599f048d6e8c7b4`,
  files `windpowerlib/oedb/power_curves.csv` (SHA-256
  `7d91ddde701ce6d0ac4cacb31fac04b38f0664921b75ca44c174ca26cd394add`) and
  `windpowerlib/oedb/turbine_data.csv` (SHA-256
  `d379379ba20fe41ec151f74ad5ddf368f9e1cce596756ccea73888d0614c3840`). These
  files were last changed upstream in commit `393c206b32` (2020-11-27).
- Retrieved 2026-12-04. Only the six rows below were kept, copied byte for byte
  with the header line.
- Licence: **ODbL-1.0**. Attribution: "Wind Turbine Library" (c) Reiner Lemoine
  Institut, from the library's metadata
  (`OpenEnergyPlatform/data-preprocessing`, `data-curation/supply.wind_turbine_library_oep-1.4.0.json`).
  The two `oedb_*.csv` files are therefore under ODbL-1.0, not under the MIT
  licence of the rest of the repository; an adapted version of them must stay
  under ODbL-1.0.

| WindSight model | oedb `turbine_type` |
|---|---|
| Enercon E-126 EP4 | `E-126/4200` |
| GE 2.5-120 | `GE120/2500` |
| Nordex N100/2500 | `N100/2500` |
| Senvion MM92 | `MM92/2050` |
| Vestas V126-3.45 | `V126/3450` |
| Vestas V90-2.0 | `V90/2000` |

For these turbines `cut_in_speed_ms` is the lowest curve speed with non-zero
power and `rated_speed_ms` the lowest curve speed with at least 99% of rated
power. `cut_out_speed_ms` keeps the earlier value of `turbine_specs.json`
unless the curve shows production above it (N100/2500: 20 -> 25 m/s, MM92:
24 -> 25 m/s). Where a table stops before cut-out (V90-2.0 at 16.5 m/s,
GE 2.5-120 at 20 m/s, E-126 EP4 at 25 m/s against 34 m/s), the last tabulated
power is held up to cut-out. The cut-out speeds, rotor diameters and hub
heights carried over from the earlier file have no cited source.

The library has rows without a curve for Senvion MM82, Siemens SWT-2.3-82,
Siemens SWT-2.3-93 and Vestas V110-2.0, and no row for GE 1.5sle, Goldwind
GW121/2500 or Sinovel SL1500/82.

## Empirical curve: Siemens SWT-2.3-VS-82

- Data: Hill of Towie open dataset (21 x SWT-2.3-VS-82), year 2019, from Zenodo
  record 22662930 (version 2.1.0, DOI 10.5281/zenodo.14870021), released by RES
  on behalf of TRIG under **CC-BY-4.0**. The curve is a derived work of that
  dataset.
- Method (details in `scripts/fit_power_curve.py`): IEC 61400-12-1-style
  method of bins on 10-minute records, 0.5 m/s bins, at least 30 records per
  bin, keeping records where the turbine was available for the whole period,
  no stop was active, the set-point was the full 2300 kW and the primary
  anemometer read at least 0.75 m/s. Negative bin means are set to 0.
- Limits: wind speed is the nacelle anemometer behind the rotor, with no
  transfer function and no air-density normalisation, so the curve is specific
  to this site and sensor. The app feeds it Open-Meteo hub-height wind, which is
  a different quantity. The bin-averaged power peaks at 2295 kW, so
  `rated_speed_ms` (first point with at least 99% of rated) is 14.99 m/s. Above
  22 m/s there are too few records; the last point (2111 kW at 21.97 m/s) is
  held to the 25 m/s cut-out.
- Result and comparison: `outputs/evaluation/power_curve_hot/fit_swt23vs82.json`.
  The 2019 fit was also checked on 2020 records, which the evaluation in
  `outputs/evaluation/baselines_hot2020` uses.

## Considered and not used

- `renewables-ninja/vwf` has curves for several of the generic turbines, but
  its `power_curves` folder is excluded from its BSD licence and "remains the
  property of the respective copyright holders", so nothing from it is stored
  here. Its `Siemens.SWT.2.3.82` column is used only to compute the summary
  comparison in `fit_swt23vs82.json`. To repeat that comparison, download
  `power_curves/Wind Turbine Power Curves ~ 5 (0.01ms with 0.00 w smoother).csv`
  at commit `5ce182d09f9d50c10be03cb7ebdc0bf41e18d86e` into `data/power_curves/raw/`
  (git-ignored; SHA-256
  `d7f657c7c2d2d12a68284426a02d6284d717e1ed7d1c546a4198dfa1a8b18251`).
- `NatLabRockies/turbine-models` (formerly NREL, BSD-3-Clause) has a
  `DOE_GE_1.5MW_77` curve, but its metadata does not name the GE variant and
  calls the curve theoretical while the values look measured (negative power
  below 3 m/s, curve ends at 21.45 m/s), so it was not used for the GE 1.5sle.
