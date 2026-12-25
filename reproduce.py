"""Check 348 recorded mask/validity pairs and the 50 s Nav2 cell comparison on CPU."""

import csv
import json
from pathlib import Path

import numpy as np

DATA = Path(__file__).resolve().parent / "data"


def patch_mask(padded, size=14):
    """DINOv2 masks an entire token if even one pixel is marked."""
    n, h, w = padded.shape
    if size <= 0 or h % size or w % size:
        raise ValueError("Expected an integral number of patches")
    return padded.reshape(n, h // size, size, w // size, size).any(axis=(2, 4))


def read_csv(name):
    with (DATA / name).open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def audit():
    records = read_csv("frames.csv")
    with np.load(DATA / "masks.npz", allow_pickle=False) as packed:
        masks = {key: packed[key] for key in packed.files}
    widths = {"person": 518, "padded": 518, "baseline": 259, "masked": 259}
    for key, width in widths.items():
        if masks[key].shape != (len(records), width, (width + 7) // 8):
            raise ValueError(f"Unexpected dimensions for {key}")
    totals = {}
    for start in range(0, len(records), 12):
        batch = slice(start, start + 12)
        fields = {
            k: np.unpackbits(a[batch], axis=-1, count=widths[k]).view(bool)
            for k, a in masks.items()
        }
        person, padded = fields["person"], fields["padded"]
        if (person & ~padded).any():
            raise ValueError("Padding removed a person pixel")
        region = padded[:, ::2, ::2]
        counts = {
            "person_pixels": person,
            "padded_pixels": padded,
            "masked_patches": patch_mask(padded),
            "baseline_valid": fields["baseline"],
            "masked_valid": fields["masked"],
            "baseline_in_mask": fields["baseline"] & region,
            "masked_in_mask": fields["masked"] & region,
        }
        for field, values in counts.items():
            per_frame = values.sum((1, 2))
            np.testing.assert_array_equal(
                per_frame, [int(r[field]) for r in records[batch]]
            )
            totals[field] = totals.get(field, 0) + int(per_frame.sum())
        for label, a in (
            ("fusion_valid", fields["masked"]),
            ("padded_fusion_pixels", region),
        ):
            totals[label] = totals.get(label, 0) + int(a[:, :256, :256].sum())

    totals["frames"] = len(records)
    totals["person_frames"] = sum(int(r["person_pixels"]) > 0 for r in records)
    totals["nav_overlap_frames"] = sum(
        int(r["nav2_person_overlap"]) > 0 for r in records
    )
    distances = [float(r["aligned_delta_pct"]) for r in records]
    totals["trajectory_median_p95_pct"] = np.round(
        np.percentile(distances, [50, 95]), 3
    ).tolist()
    cells = read_csv("nav2-cells.csv")
    if len(set((r["local_row"], r["local_col"]) for r in cells)) != len(cells):
        raise ValueError("Duplicate grid cell")
    before = np.array([int(r["masked_cost"]) >= 99 for r in cells])
    after = np.array([int(r["unmasked_cost"]) >= 99 for r in cells])
    totals["nav2_50s"] = dict(
        cells=len(cells),
        masked=int(before.sum()),
        unmasked=int(after.sum()),
        added=int((after & ~before).sum()),
    )
    return totals


if __name__ == "__main__":
    print(json.dumps(audit(), indent=2))
