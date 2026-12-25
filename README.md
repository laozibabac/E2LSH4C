# E2LSH4C

Reproduction code and measurements for *E2LSH4C: A Fully Dynamic
Algorithm for ℓ₂ Chamfer Distance*. E2LSH4C maintains sampling weights with
nested Euclidean locality-sensitive hashing and estimates directed Chamfer
distance by sampling from first-collision layers.

## Environment

- Windows 10 x64, Intel Core i7-11800H, 16 GB RAM, one thread per run
- C++17, MinGW-w64 GCC 13.1.0 (`-O3 -march=native`), CMake 3.20+, Ninja
- Python 3.12, NumPy 2.3.2, h5py 3.16.0

Run the commands in PowerShell at the repository root.

## Rebuild Tables 2–6 from the included measurements

Only Python is needed for this step.

```powershell
python scripts/tables.py
```

## Prepare data and build

Place the following files in `downloads/`. Keep the text archive zipped
and decompress the two Fashion-MNIST image files.

| Source                                                                                                                                    | Files                                                                                          |
| ----------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------- |
| [Text Embedding](https://proceedings.neurips.cc/paper_files/paper/2023/file/d2fe3a5711a6d488da9e9a78b84ee24c-Supplemental-Conference.zip) | `NeurIPS-2023-near-linear-time-algorithm-for-the-chamfer-distance-Supplemental-Conference.zip` |
| [Fashion-MNIST](https://github.com/zalandoresearch/fashion-mnist/tree/master/data/fashion)                                                | `train-images-idx3-ubyte`, `t10k-images-idx3-ubyte`                                            |
| [SIFT](https://ann-benchmarks.com/sift-128-euclidean.hdf5)                                                                                | `sift-128-euclidean.hdf5`                                                                      |
| [GIST](https://ann-benchmarks.com/gist-960-euclidean.hdf5)                                                                                | `gist-960-euclidean.hdf5`                                                                      |

```powershell
python -m pip install numpy==2.3.2 h5py==3.16.0
python scripts/prepare.py
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_COMPILER=g++
cmake --build build --parallel 4
```

## Run the experiments

Run all 19 scenarios and print the tables from the new measurements.

```powershell
python scripts/run.py
python scripts/tables.py runs
```

`run.py` automatically combines the measurements into `runs/queries.csv` and
`runs/timings.csv` using the same columns and row order as the files in
`results/`. The included measurements in `results/` stay unchanged.

To run a single dataset or scenario, use `text`, `fashion`, `sift`, or `gist`.
The static scenarios are `clean` and `out`. The dual-dynamic scenarios are
`dual` and `dual_out`. Table 6 uses `large` on Fashion-MNIST, SIFT, and GIST.
Each scenario is saved in `runs/<dataset>/<scenario>/`. Once all 19 scenarios
are present, rerunning any of them also refreshes both combined files.

```powershell
python scripts/prepare.py text
python scripts/run.py text
python scripts/run.py gist clean
python scripts/run.py fashion large
```

## Accuracy vs. query time

See the [experiment and plotting commands](scripts/accuracy_time/README.md)
and the [measurements and figure](results/accuracy_time/README.md).

## Robustness to multiple outliers

See the [experiment and plotting commands](scripts/robustness/README.md)
and the [protocol, measurements and table](results/robustness/README.md).
