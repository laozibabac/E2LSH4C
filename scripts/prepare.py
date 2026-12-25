"""Prepare the point sets for Tables 2–6 from the files in downloads/."""

import argparse
import io
import struct
import zipfile
from contextlib import contextmanager

import h5py
import numpy as np

from protocol import DATA, ROOT

DOWNLOADS = ROOT / "downloads"
TEXT_ZIP = "NeurIPS-2023-near-linear-time-algorithm-for-the-chamfer-distance-Supplemental-Conference.zip"


def images(name):
    path = DOWNLOADS / name
    with path.open("rb") as f:
        magic, count, height, width = struct.unpack(">IIII", f.read(16))
        if (magic, height, width) != (2051, 28, 28):
            raise ValueError(f"invalid IDX image header in {path}")
        return np.fromfile(f, dtype=np.uint8).reshape(count, 784)


@contextmanager
def sources(dataset, dim):
    if dataset == "text":
        with zipfile.ZipFile(DOWNLOADS / TEXT_ZIP) as z:
            yield tuple(np.load(io.BytesIO(z.read(f"supplementary/federalist/federalist_{n}.npy")))
                        for n in (84, 85))
    elif dataset == "fashion":
        yield images("train-images-idx3-ubyte"), images("t10k-images-idx3-ubyte")
    else:
        with h5py.File(DOWNLOADS / f"{dataset}-{dim}-euclidean.hdf5", "r") as h5:
            yield h5["train"], h5["test"]


def write_points(directory, name, points, with_outlier):
    """Store (row count, dimension) as uint64 followed by row-major float32."""
    count, dim = points.shape
    clean = directory / f"{name}.f32bin"
    augmented = directory / f"{name}_with_outlier.f32bin"
    # Stream large datasets in bounded chunks and accumulate centroids in float64.
    total = np.zeros(dim, dtype=np.float64)
    with clean.open("wb") as f:
        f.write(struct.pack("<QQ", count, dim))
        for start in range(0, count, 8192):
            rows = np.asarray(points[start:start + 8192], dtype="<f4")
            if not np.isfinite(rows).all():
                raise ValueError(f"nonfinite coordinate in {name}")
            rows.tofile(f)
            if with_outlier:
                total += rows.sum(axis=0, dtype=np.float64)

    if with_outlier:
        centroid = total / count
        first = np.asarray(points[0], dtype="<f4").astype(np.float64)
        outlier = centroid + 0.1 * count * (first - centroid)
        with clean.open("rb") as src, augmented.open("wb") as dst:
            dst.write(struct.pack("<QQ", count + 1, dim))
            src.seek(16)
            while block := src.read(8 * 1024 * 1024):
                dst.write(block)
            outlier.astype("<f4").tofile(dst)


def prepare(dataset):
    folder, base, dim, na, nb, _, _, large = DATA[dataset]
    directory = ROOT / "data" / folder
    with sources(dataset, dim) as (a, b):
        if a.shape != (na, dim) or b.shape != (nb, dim):
            raise ValueError(f"wrong input shapes for {dataset}: {a.shape}, {b.shape}")
        directory.mkdir(parents=True, exist_ok=True)
        write_points(directory, base, a, True)
        # In Table 6 the original query stream becomes the new static set A.
        write_points(directory, "query", b, large is not None)
    print(f"Prepared {directory}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=DATA, nargs="?", help="default: all four datasets")
    args = parser.parse_args()
    for name in ([args.dataset] if args.dataset else DATA):
        prepare(name)
