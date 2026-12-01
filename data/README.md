# Input data

The Bangladesh Meteorological Department (BMD) monthly reports are not
redistributed with this repository. Place them here:

```
data/
├── data_monlty_bd_climate_data/
│   ├── Humidity_Report.csv
│   ├── Maximum_Temperature_Report.csv
│   ├── Minimum_Temperature_Report.csv
│   ├── Rainfall_Report.csv
│   ├── Cloud_Cover_Report.csv
│   ├── WindSpeed_Report.csv
│   ├── Sunshine_Report.csv
│   └── Solar_Radiation_Report.csv
└── station_coordinates.csv
```

Each report is a single-column CSV whose values are tab-delimited text: a title
line, a header line, and one row per station-month. The solar-radiation file also
carries a `Decade` column with three rows per month.

`station_coordinates.csv` has the columns `station`, `station_id`, `latitude`,
`longitude`.

Stage E0 validates every file before analysis: row counts, station identifiers,
duplicate station-months, calendar domain and physical bounds. If the files differ
from the schema above, E0 fails with a message naming the file and the failing
check.
