"""Replay the complete recorded hallway through the isolated Nav2 costmap."""

import hashlib
import json
from pathlib import Path
from time import monotonic

import numpy as np
import rclpy
from lifecycle_msgs.msg import State, Transition
from lifecycle_msgs.srv import GetState
from nav2_msgs.srv import ClearEntireCostmap

from depth_geometry import project_depth
from hallway_frames import HallwayFrames, SOURCE, FRAMES_PER_SECOND
from verify_nav import CostmapVerifier, body_cell_indices


def timestamp(message):
    stamp = message.header.stamp
    return stamp.sec * 1_000_000_000 + stamp.nanosec


def run():
    clip = HallwayFrames()
    rclpy.init()
    node = CostmapVerifier()
    static = SOURCE / "masked-corridor.nvblx"
    start_hash = hashlib.sha256(static.read_bytes()).hexdigest()
    grids, person_counts = [], []
    try:
        first = clip.depth(0)
        node.sample = np.zeros_like(first), clip.intrinsics[0], clip.poses[0]
        state = node.call(node.state, GetState.Request()).current_state.id
        if state == State.PRIMARY_STATE_UNCONFIGURED:
            node.transition(Transition.TRANSITION_CONFIGURE)
            state = State.PRIMARY_STATE_INACTIVE
        if state == State.PRIMARY_STATE_INACTIVE:
            node.transition(Transition.TRANSITION_ACTIVATE)
        node.spin_for(0.45)
        node.call(node.clear, ClearEntireCostmap.Request())

        for index in range(len(clip.poses)):
            depth, calibration, pose = (
                clip.depth(index),
                clip.intrinsics[index],
                clip.poses[index],
            )
            sample_stamp = node.get_clock().now().nanoseconds
            node.sample = depth, calibration, pose
            deadline = monotonic() + 2.0
            present = monotonic() + 1.0 / FRAMES_PER_SECOND
            accepted_cloud = None
            while monotonic() < deadline:
                rclpy.spin_once(node, timeout_sec=0.025)
                if accepted_cloud is None and node.latest_cloud is not None:
                    cloud_stamp = timestamp(node.latest_cloud)
                    if cloud_stamp >= sample_stamp:
                        accepted_cloud = cloud_stamp
                if (
                    monotonic() >= present
                    and accepted_cloud is not None
                    and node.latest_grid is not None
                    and timestamp(node.latest_grid) >= accepted_cloud + 100_000_000
                ):
                    break
            else:
                raise TimeoutError(f"No updated costmap for hallway frame {index}")

            grid, info = node.grid()
            grids.append(grid.astype(np.int8))
            xyz, rr, cc = project_depth(
                depth,
                calibration[0, 0],
                calibration[1, 1],
                calibration[0, 2],
                calibration[1, 2],
                stride=3,
            )
            people = xyz[clip.person[index, rr, cc]] @ pose[:3, :3].T + pose[:3, 3]
            people = people[(people[:, 2] >= -0.65) & (people[:, 2] <= 1.50)]
            occupied = body_cell_indices(people, info)
            person_counts.append(
                int((grid[occupied[:, 0], occupied[:, 1]] >= 99).sum())
            )
            if (index + 1) % 60 == 0:
                print(
                    f"Nav2 grid received for {index + 1}/{len(clip.poses)} frames",
                    flush=True,
                )

        assert hashlib.sha256(static.read_bytes()).hexdigest() == start_hash
        root = Path(__file__).resolve().parent
        first_grid = grids[0]
        assert any(np.any(grid != first_grid) for grid in grids[1:])
        np.savez_compressed(
            root / "nav2-replay.npz",
            grids=np.stack(grids),
            person_counts=np.asarray(person_counts),
            resolution=info.resolution,
            origin=(info.origin.position.x, info.origin.position.y),
        )
        summary = dict(
            frames=len(grids),
            video_fps=FRAMES_PER_SECOND,
            person_overlap_frames=int(np.count_nonzero(person_counts)),
            person_overlap_cells_at_50s=person_counts[250],
            max_person_overlap_cells=max(person_counts),
            static_map_sha256_unchanged=start_hash,
        )
        (root / "nav2-replay-summary.json").write_text(
            json.dumps(summary, indent=2) + "\n"
        )
        print(json.dumps(summary, indent=2))
        node.transition(Transition.TRANSITION_DEACTIVATE)
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    run()
