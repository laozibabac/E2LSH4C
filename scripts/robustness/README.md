# Robustness to multiple outliers

Run the commands from the repository root. The [protocol and archived results](../../results/robustness/README.md)
cover the six new configurations and two existing controls on all four datasets.

## Regenerate the archived table

To produce the table from the archived measurements, run

```powershell
python -m pip install matplotlib==3.10.6
python scripts/robustness/plot.py results/robustness
```

The script reads `summary.csv` and writes a vector PDF (`robustness.pdf`)
and a 300 dpi image (`robustness.png`) in the same directory. It formats
MARE to four decimal places and compares the unrounded values to select
the lower error in each pair.

## Run the six configurations

Use the [repository environment and build instructions](../../README.md#prepare-data-and-build).
If the data files already exist, skip data preparation and rebuild the
benchmarks to enable the extra rows of static A. Keep the included
`results/queries.csv` and `results/timings.csv` available for the controls.

```powershell
cmake --build build --parallel 4
python scripts/robustness/experiment.py
python scripts/robustness/plot.py
```

The experiment runs E2LSH4C and QT-LAYER one process at a time. The four
datasets, six configurations, two methods and five seeds give 240 new
measurements. The script reads the exact distances of the clean input
and computes the additional contribution from the new points.

For each configuration, `outliers.py` calibrates one set of coordinates
shared by both methods and all seeds. The benchmark maps the clean A file
and one temporary file of up to 64 extra rows. The largest such file is
245,776 bytes, including its header. The original input files stay unchanged.

Both commands write to `runs/robustness/`. The CSV files are refreshed
after each completed configuration. Wait for all 240 runs before generating the table.
Rerunning the experiment starts from the first configuration and replaces
the previous measurements in this directory.
