# Prepared benchmark inputs

These are the 3DStock-derived slices used by the paper. Reproduction starts from these files and does not require access to the source database.

| File in `test_data/` | Use |
|---|---|
| `harrow.csv` | Domestic benchmark and stock overview; 30,178 premises |
| `subsample.csv` | Fixed 3,000-premise slice used by the results notebooks |
| `hospitality.parquet` | Non-domestic hospitality benchmark |
| `shop.parquet` | Non-domestic shops benchmark |
| `warehouse.parquet` | Non-domestic warehouses benchmark |

Domestic `log_*` fields use base-10 logarithms. The domestic loader derives physical floor area, volume, storeys, EPC energy intensity and carbon intensity from these fields. Annual energy is the premise-level product of floor area and EPC energy intensity, not metered consumption. Geometry is WKT in EPSG:27700 and is excluded from generator fitting. EPC rating, heating description and window description are categorical attributes. The notebook slice already contains storeys in physical units.

The non-domestic loader uses activity, building age, construction material, storeys and gross internal floor area. It excludes missing/non-finite entries and non-positive storeys or floor area. The resulting hospitality, shop and warehouse benchmarks have 4,732, 38,652 and 7,669 rows respectively. Their tested aggregate is floor area; these slices do not supply the domestic energy calculation.

`experiments/datasets.py` defines the exact column selection and transformations. Each real-data experiment uses a seeded sample of 2,000 rows and generates the same number of synthetic records. Logarithmic and physical-unit conditions are evaluated in original units. The two preprocessing conditions use their recorded, distinct sampling seeds.

Input checksums are recorded in `results/reference/manifest.json`. Do not edit the slices in place when comparing results with the paper.
