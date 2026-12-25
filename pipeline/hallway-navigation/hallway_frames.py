"""Prepare aligned replay observations from the existing LingBot-Map experiment."""

from pathlib import Path

import numpy as np

SOURCE = Path(__file__).resolve().parent.parent / "hallway-person-mask"
FRAMES_PER_SECOND = 5
MIN_DEPTH = 0.15
MAX_DEPTH = 4.0


class HallwayFrames:
    def __init__(self, source=SOURCE):
        with (
            np.load(source / "masked.npz") as masked,
            np.load(source / "baseline.npz") as unmasked,
        ):
            self.rgb = unmasked["color"]
            self.unmasked = unmasked["depth"]
            self.unmasked_conf = unmasked["confidence"]
            self.intrinsics = unmasked["intrinsics"]
            static_depth = masked["depth"]
            static_conf = masked["confidence"]
            optical_to_map = np.eye(4, dtype=np.float32)
            optical_to_map[:3, :3] = [[0, 0, 1], [-1, 0, 0], [0, -1, 0]]
            self.poses = optical_to_map @ masked["camera_to_world"]
            np.testing.assert_array_equal(self.rgb, masked["color"])
        with np.load(source / "person-masks.npz") as masks:
            self.person = masks["person"][:, ::2, ::2]
            self.padded = masks["padded"][:, ::2, ::2]
        assert self.unmasked.shape == static_depth.shape == self.person.shape
        assert np.count_nonzero(static_depth[self.padded]) == 0
        stable = (
            ~self.padded
            & (self.unmasked > MIN_DEPTH)
            & (static_depth > MIN_DEPTH)
            & (self.unmasked_conf > 1.5)
            & (static_conf > 1.5)
            & np.isfinite(self.unmasked)
            & np.isfinite(static_depth)
        )
        self.scale = np.empty(len(self.rgb), dtype=np.float32)
        for index, keep in enumerate(stable):
            if np.count_nonzero(keep) < 100:
                raise ValueError(f"프레임 {index}의 정적 깊이 대응점이 부족합니다")
            self.scale[index] = np.median(
                static_depth[index, keep] / self.unmasked[index, keep]
            )
        if not np.isfinite(self.scale).all() or np.any(self.scale <= 0):
            raise ValueError("깊이를 지도 좌표에 정합할 수 없습니다")
        self.raw = np.memmap(source / "frames.rgb", mode="r", dtype=np.uint8).reshape(
            -1, 518, 518, 3
        )
        np.testing.assert_array_equal(self.raw[:, ::2, ::2], self.rgb)

    def depth(self, index):
        values = self.unmasked[index] * self.scale[index]
        valid = (self.unmasked_conf[index] > 1.5) & np.isfinite(values)
        return np.ascontiguousarray(np.where(valid, values, 0), dtype=np.float32)
