# Accuracy vs. query time

Run these commands from the repository root. To redraw the
[archived figure](../../results/accuracy_time/README.md) from its 40 points,
install Matplotlib and run the plotter.

```powershell
python -m pip install matplotlib==3.10.6
python scripts/accuracy_time/plot.py results/accuracy_time
```

## Measure and plot

Follow [Prepare data and build](../../README.md#prepare-data-and-build) once.
Keep the included `results/queries.csv` in place. The experiment reuses its
exact distances and runs both estimators for every budget and seed.

```powershell
python scripts/accuracy_time/experiment.py
python scripts/accuracy_time/plot.py
```

The default is static A with one outlier and a sliding window over B (`out`).

| Dataset   | Sampling budgets       |
| --------- | ---------------------- |
| `text`    | 60, 100, 150, 225, 300 |
| `fashion` | 50, 100, 200, 300, 400 |
| `sift`    | 75, 150, 300, 450, 600 |
| `gist`    | 75, 150, 300, 450, 600 |

The experiment saves `queries.csv`, `timings.csv` and `points.csv` in
`runs/accuracy_time/out/`. The plotter reads `points.csv` and writes
`accuracy_time.pdf` and `accuracy_time.png` in the same directory.

## Other scenarios and budgets

Select one scenario with `--case`. Use `clean` or `out` for static A,
`dual` or `dual_out` for two dynamic sets, or `large` for the large-window
experiment. The default dataset selection includes every dataset available
for that scenario. The large-window experiment excludes Text Embedding.

Pass a shared budget list to both algorithms on the selected datasets.

```powershell
python scripts/accuracy_time/experiment.py --case dual_out --datasets text sift --budgets "75,100,150,200,300"
python scripts/accuracy_time/plot.py runs/accuracy_time/dual_out
```

To set different budgets for each dataset, prefix each list with its name.
Any selected dataset without an override keeps its default list.

```powershell
python scripts/accuracy_time/experiment.py --case clean --datasets fashion gist --budgets "fashion=50,100,200" "gist=75,150,300"
python scripts/accuracy_time/plot.py runs/accuracy_time/clean
```

Use distinct, increasing positive integers. A budget must exceed the number
of nonempty layers at every query. Each invocation writes its selected
measurements to `runs/accuracy_time/<case>/`, replacing the previous CSVs
for that case. Run the plotter again after changing the measurements.
