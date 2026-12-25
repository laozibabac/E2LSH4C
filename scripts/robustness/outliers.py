"""Calibrate extra rows of static A against the actual FIFO windows of B."""

import struct

import numpy as np

from protocol import DATA, ROOT, schedule

# Number of points, ratio of largest to smallest radius, target multiple of D0.
GROUPS = {
    "A1": (4, 1, 1.0), "A2": (16, 1, 1.0), "A3": (64, 1, 1.0),
    "B1": (16, 16, 0.5), "B2": (16, 16, 1.0), "B3": (16, 16, 4.0),
}


def matrix(path, n, d):
    with path.open("rb") as f:
        if struct.unpack("<QQ", f.read(16)) != (n, d) or path.stat().st_size != 16 + 4*n*d:
            raise ValueError(f"Unexpected point set in {path}")
    return np.memmap(path, dtype="<f4", mode="r", offset=16, shape=(n, d))


def geometry(ds):
    folder, stem, dim, na, nb, *_ = DATA[ds]
    directory = ROOT / "data" / folder
    a = matrix(directory / f"{stem}.f32bin", na, dim)
    # Use the same chunking and precision as prepare.py.
    center = np.zeros(dim, dtype=np.float64)
    for start in range(0, na, 8192):
        center += a[start:start + 8192].sum(axis=0, dtype=np.float64)
    center /= na
    rng = np.random.default_rng(2026)
    # Distinct row IDs can have identical coordinates, notably in Text Embedding.
    indices, directions = [], []
    for i in np.r_[0, 1 + rng.choice(na - 1, 256, replace=False)]:
        delta = a[i] - center
        length = np.linalg.norm(delta)
        if length and not any(np.allclose(delta / length, u) for u in directions):
            indices.append(i)
            directions.append(delta / length)
        if len(indices) == 64:
            break
    if len(indices) != 64 or indices[0] != 0:
        raise ValueError(f"Insufficient distinct directions in {ds}")
    b = matrix(directory / "query.f32bin", nb, dim) - center
    return center, indices, np.array(directions), b, 0.1 * na * np.linalg.norm(a[0] - center)


def configurations(ds, d0):
    center, indices, directions, b, original_radius = geometry(ds)
    (window, _, _), steps, _ = schedule(ds, "clean")
    windows = [slice(s + 1 - window, s + 1) for s in steps]
    norm_b = np.einsum("ij,ij->i", b, b)
    projections = directions @ b.T

    def contribution(squared):
        return np.array([np.sqrt(squared[:, w].min(axis=1)).sum() for w in windows])

    yield "original", indices[:1], [original_radius], None, None
    for group, (count, ratio, scale) in GROUPS.items():
        target = d0 * scale
        weights = np.geomspace(1.0, ratio, count)
        # ||r*u - (b-center)||^2, using the same directions throughout calibration.
        def mean_distance(radius):
            r = radius * weights[:, None]
            squared = norm_b + r * (r - 2 * projections[:count])
            return contribution(squared).mean()

        low, high = 0.0, 2 * target / weights.sum()
        if not mean_distance(low) < target < mean_distance(high):
            raise ValueError(f"Unbracketed radius for {ds}/{group}")
        for _ in range(45):
            mid = (low + high) / 2
            if mean_distance(mid) < target:
                low = mid
            else:
                high = mid
        radii = weights * ((low + high) / 2)
        rows = (center + radii[:, None] * directions[:count]).astype("<f4")
        # Recompute truth from the exact float32 rows the estimators will read.
        offsets = rows - center
        norm_a = np.einsum("ij,ij->i", offsets, offsets)
        added = contribution(norm_a[:, None] + norm_b - 2 * (offsets @ b.T))
        if not np.isclose(added.mean(), target, rtol=1e-6, atol=0):
            raise ValueError(f"Calibration failed for {ds}/{group}")
        yield group, indices[:count], radii, rows, added
