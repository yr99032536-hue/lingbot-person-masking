"""Backproject valid depth samples in a rectified optical frame."""

import numpy as np


def project_depth(depth, fx, fy, cx, cy, stride=1, min_depth=0.15, max_depth=4.0):
    """Return XYZ in the camera optical frame and their source pixel indices."""
    grid = depth[::stride, ::stride]
    valid = np.isfinite(grid) & (grid >= min_depth) & (grid <= max_depth)
    rows, cols = np.nonzero(valid)
    z = grid[rows, cols]
    u, v = cols * stride, rows * stride
    xyz = np.column_stack(((u - cx) * z / fx, (v - cy) * z / fy, z))
    return np.ascontiguousarray(xyz, dtype=np.float32), v, u
