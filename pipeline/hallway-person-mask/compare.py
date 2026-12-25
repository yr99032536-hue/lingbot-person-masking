"""Verify the paired replay."""

import json
from pathlib import Path

import numpy as np

root = Path(__file__).parent
with np.load(root / "person-masks.npz") as archive:
    exact = archive["person"]
    padded = archive["padded"]
raw = np.memmap(root / "frames.rgb", mode="r", dtype=np.uint8).reshape(-1, 518, 518, 3)
with np.load(root / "baseline.npz") as archive:
    depth0, conf0, poses0, color0 = [
        archive[name] for name in ("depth", "confidence", "camera_to_world", "color")
    ]
with np.load(root / "masked.npz") as archive:
    depth1, conf1, poses1, color1 = [
        archive[name] for name in ("depth", "confidence", "camera_to_world", "color")
    ]
np.testing.assert_array_equal(color0, color1)
np.testing.assert_array_equal(color0, raw[:, ::2, ::2])
mask_259 = padded[:, ::2, ::2]
valid0 = (depth0 > 0) & (depth0 <= 4) & (conf0 > 1.5)
valid1 = (depth1 > 0) & (depth1 <= 4) & (conf1 > 1.5)
assert not np.any(valid1 & mask_259)
assert len(poses0) == len(poses1) == len(raw)

base = poses0[:, :3, 3].astype(np.float64)
masked = poses1[:, :3, 3].astype(np.float64)
center_base = base - base.mean(axis=0)
center_masked = masked - masked.mean(axis=0)
u, singular, vt = np.linalg.svd(center_masked.T @ center_base)
sign = np.ones(3)
sign[-1] = np.sign(np.linalg.det(u @ vt))
rotation = (u * sign) @ vt
if np.sum(center_masked**2) == 0 or not np.any(np.ptp(base, axis=0)):
    raise ValueError("Trajectory alignment requires camera motion")
scale = (singular * sign).sum() / np.sum(center_masked**2)
aligned = center_masked @ rotation * scale + base.mean(axis=0)
deviation = np.linalg.norm(base - aligned, axis=1)
span = np.linalg.norm(np.ptp(base, axis=0))
summary = dict(
    frames=len(raw),
    source_fps=5,
    frames_with_person_class=int(exact.any(axis=(1, 2)).sum()),
    baseline_valid_samples_under_mask=int((valid0 & mask_259).sum()),
    masked_valid_samples_under_mask=int((valid1 & mask_259).sum()),
    baseline_valid_samples=int(valid0.sum()),
    masked_valid_samples=int(valid1.sum()),
    trajectory_alignment_scale=float(scale),
    relative_trajectory_median_percent=float(100 * np.median(deviation) / span),
    relative_trajectory_p95_percent=float(100 * np.percentile(deviation, 95) / span),
)
(root / "comparison-summary.json").write_text(json.dumps(summary, indent=2) + "\n")
