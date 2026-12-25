import json
import sys
import unittest
from contextlib import ExitStack
from pathlib import Path

import numpy as np
from reproduce import DATA, audit, patch_mask

pipeline = Path(__file__).resolve().parents[1] / "pipeline"
sys.path.insert(0, str(pipeline / "hallway-navigation"))
sys.path.insert(0, str(pipeline / "hallway-person-mask"))

try:
    import torch
except ModuleNotFoundError:
    torch = None


class Results(unittest.TestCase):
    def test_recorded_frames(self):
        totals = audit()
        paired = json.loads((DATA / "comparison-summary.json").read_text())
        self.assertEqual(totals["frames"], 348)
        self.assertEqual(totals["person_frames"], 205)
        self.assertEqual(totals["masked_patches"], 10596)
        for k in ["baseline", "masked"]:
            self.assertEqual(
                totals[k + "_in_mask"], paired[k + "_valid_samples_under_mask"]
            )
            self.assertEqual(totals[k + "_valid"], paired[k + "_valid_samples"])
        self.assertEqual(totals["masked_in_mask"], 0)
        self.assertEqual(totals["fusion_valid"], 20660302)
        self.assertEqual(
            totals["nav2_50s"], dict(cells=28, masked=16, unmasked=28, added=12)
        )
        self.assertEqual(totals["nav_overlap_frames"], 177)

    def test_patch_boundary(self):
        mask = np.zeros((1, 28, 28), bool)
        mask[0, 13, 13:15] = True
        np.testing.assert_array_equal(patch_mask(mask), [[[1, 1], [0, 0]]])

    def test_backprojection_excludes_invalid_returns(self):
        from depth_geometry import project_depth

        depth = np.array([[1, 0, np.nan], [0.05, 5, 2]])
        xyz, rows, cols = project_depth(depth, 2, 2, 0, 0)
        np.testing.assert_array_equal(xyz, [[0, 0, 1], [2, 1, 2]])
        np.testing.assert_array_equal(rows, [0, 1])
        np.testing.assert_array_equal(cols, [0, 2])

    @unittest.skipIf(torch is None, "Requires optional PyTorch")
    def test_direct_forward_on_overlapping_windows(self):
        from reconstruct import PersonMask

        class Encoder(torch.nn.Module):
            def forward(self, pixels, masks=None):
                self.mask = masks

        class Aggregator(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.patch_embed = Encoder()

            def forward(self, images):
                self.patch_embed(images.flatten(0, 1))

        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.aggregator = Aggregator()

            def forward(self, images):
                self.aggregator(images)
                depth = torch.ones_like(images[:, :, 0])
                return dict(depth=depth.unsqueeze(-1), depth_conf=depth.clone())

        images = torch.zeros(4, 3, 28, 28)
        pixels = torch.zeros(4, 28, 28, dtype=torch.bool)
        pixels[2, 3, 18] = True
        adapter = PersonMask(images, pixels, 14)
        m = Model()
        with ExitStack() as stack:
            adapter.hooks(m, stack)
            for i in (0, 1):
                out = m.forward(images[None, i : i + 3])
                expected = ~pixels[i : i + 3]
                torch.testing.assert_close(out["depth"][0, ..., 0], expected.float())
                torch.testing.assert_close(out["depth_conf"][0], expected.float())
                np.testing.assert_array_equal(
                    m.aggregator.patch_embed.mask,
                    patch_mask(pixels[i : i + 3].numpy()).reshape(3, -1),
                )
            with self.assertRaises(RuntimeError):
                m.forward(images[None].clone())
        self.assertEqual(adapter.seen_frames, set(range(4)))
        self.assertEqual(adapter.masked_forward_patches, 2)
        self.assertTrue(m.forward(images[None])["depth"].all())
